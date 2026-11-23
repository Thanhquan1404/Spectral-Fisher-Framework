# Configuration Guide (`configs/`)

All experiment protocols, datasets, models, hardware profiles, and HPO settings are defined declaratively in YAML files under `configs/`. You can adjust dataset scopes, model hyperparameters, hardware limits, and scenario grids without modifying Python code.

---

## Directory Structure

```text
configs/
├── default.yaml                          # Global hardware profiles, CV/seed/threshold protocol, paths, monitoring
├── adbench/
│   ├── classical_selected_19.yaml        # 19 primary ADBench Classical tabular datasets (Table 1, RQ1-RQ4, RQ6)
│   ├── classical_all_47.yaml             # All 47 ADBench Classical tabular datasets (Table S1 & RQ5)
│   ├── scalability_donors.yaml           # 11_donors scaling ladder from 10k to 500k samples (RQ4)
│   ├── synthetic.yaml                    # 4 synthetic outlier archetypes: global, cluster, local, dependency (RQ3)
│   ├── cv_res18.yaml                     # Optional ResNet-18 CV benchmark pool (disabled by default)
│   └── nlp_bert.yaml                     # Optional BERT NLP benchmark pool (disabled by default)
├── model/
│   ├── sff_od.yaml                       # Proposed SFF_OD spectral Fisher detector
│   ├── spectral_baselines.yaml           # DVM_AD, KNFST, PCA
│   ├── classical_baselines.yaml          # OCSVM, KNN, IForest, LOF, ECOD, COPOD
│   ├── deep_baselines.yaml               # DRLAD, NeuTraL_AD, DeepSVDD, AutoEncoder, LUNAR, DIF
│   └── metric_ablation.yaml              # RQ6 1-NN metric baselines + RQ5.2 LDA_NoGraph
├── scenario/
│   ├── rq1_effectiveness.yaml            # RQ1 multi-dataset benchmark + Friedman/Nemenyi/Wilcoxon tests
│   ├── rq2_robustness.yaml               # RQ2 stressors: irrelevant features, duplicates, label flips
│   ├── rq3_synthetic.yaml                # RQ3 synthetic taxonomy diagnosis
│   ├── rq4_scalability.yaml              # RQ4 runtime repeats & psutil memory scaling
│   ├── rq5_ablation_viz.yaml             # RQ5 k_neighbors, graph weights vs LDA, gamma & visualizations
│   └── rq6_metric_ablation.yaml          # RQ6 1-NN distance metric ablation under irrelevant features
├── hpo/
│   ├── default_hpo.yaml                  # Isolated 60/20/20 HPO protocol writing to outputs/hpo/
│   └── spaces/                           # Hyperparameter search spaces (sff_od, classical_baselines, deep_baselines)
├── external/
│   └── dashboard.yaml                    # Channel 2 Rich dashboard theme colors, comparison metrics & limits
└── experiment/
    ├── quick_smoke.yaml                  # Minimal 2-dataset smoke preset for rapid validation
    ├── deep_baselines_gpu.yaml           # GPU-accelerated deep baseline preset
    └── paper_rq1_to_rq6.yaml             # Declarative manifest for all paper experiments
```

---

## Precedence & Isolation Rules

When `src/shared_helpers/config_loader.py` resolves a benchmark run, values merge from lowest to highest priority:

1. **`configs/default.yaml`** (baseline hardware, protocol, paths, monitoring)
2. **Selected leaf configs** (`configs/adbench/<pool>.yaml`, `configs/model/<group>.yaml`, `configs/scenario/<rq>.yaml`)
3. **`configs/experiment/<preset>.yaml`** (`overrides` block for `protocol`, `hardware`, `data`, or `scenario`)
4. **Runtime / Environment overrides** (e.g., `SFF_HARDWARE_PROFILE=nvidia_cuda` or explicit function/CLI arguments)

### Strict HPO Isolation

`configs/hpo/` is **never merged** into benchmark experiment configs:
- Benchmark experiments use 5-fold CV and write under `outputs/<RQ>/<run_time_id>/` (e.g., `outputs/RQ1/{run_time_id}/{folds,statistic/figures}/`).
- HPO studies use `configs/hpo/default_hpo.yaml` (`train/val/test = 60/20/20`) and write exclusively to `outputs/hpo/`.

---

## File-by-File Field Reference

### 1. `configs/default.yaml`

| Section | Key | Meaning |
| --- | --- | --- |
| `hardware` | `active_profile` | `"auto"` (detects NVIDIA CUDA -> Apple MPS -> CPU) or explicit `"cpu_only"`, `"apple_silicon_mps"`, `"nvidia_cuda"`, `"nvidia_cuda_6gb"`. |
| `hardware` | `classical_models_force_cpu` | Keeps spectral/classical detectors on CPU even when deep models use CUDA or MPS. |
| `hardware.profiles.<name>` | `device`, `vram_limit_gb`, `amp_enabled`, `max_deep_batch_size`, `pin_memory`, `clear_cuda_cache_per_fold`, `mps_fallback_to_cpu` | Per-resource execution constraints (e.g., `vram_limit_gb: 8.0` and AMP `fp16` on NVIDIA CUDA GPUs). |
| `protocol` | `n_splits`, `stratified` | Cross-validation fold count (`5`) and stratification flag. |
| `protocol` | `base_seed`, `stochastic_seeds`, `timing_repeats` | Reproducibility seeds (`[42..46]` for stochastic/deep models) and RQ4 repeat count. |
| `protocol` | `calibration_nu`, `threshold_mode` | Unified empirical quantile threshold `(1 - nu)` on training normal scores (`nu = 0.1`). |
| `protocol.preprocessing` | `scaler`, `fit_on_train_only` | Fold scaler name and strict train-fold-only fit invariant (`true`). |
| `paths` | `data_root`, `models_dir`, `outputs_experiments_dir`, `outputs_hpo_dir`, `logs_dir` | Relative workspace directories (`data_root: "adbench"`). |
| `monitoring` | `progress_state_filename`, `refresh_hz`, `log_level` | Two-terminal structured logger + Rich TUI refresh controls. |

### 2. `configs/adbench/*.yaml`

Every data pool shares the same top-level structure:
- `pool_name`: Logical identifier (`classical_selected_19`, `classical_all_47`, etc.).
- `subdir`: Folder under `paths.data_root` (`Classical`, `Synthetic_datasets`, `CV_by_Res18`, `NLP_by_BERT`).
- `enabled`: Boolean toggle (`cv_res18.yaml` and `nlp_bert.yaml` ship as `false` until needed).
- `max_samples`: Integer row cap per dataset (`null` uses full dataset; set e.g. `2000` for fast runs).
- `datasets`: Canonical list of dataset stems in the pool (`.npz` extension omitted).
- `selected_datasets`: Optional subset filter. Keep `[]` to run all entries in `datasets`, or list stems such as `["2_annthyroid", "14_glass"]` to run only those datasets.
- `subset_sizes`: Sample-count ladder (populated in `scalability_donors.yaml`).

### 3. `configs/model/*.yaml`

Each file defines `group` and a `models` mapping where each model entry contains:
- `family`: `"spectral"`, `"classical"`, `"deep"`, or `"ablation"`.
- `adapter`: Target model adapter key resolved by the infrastructure registry.
- `deterministic`: If `true`, runs once per fold; if `false`, iterates across `protocol.stochastic_seeds`.
- `device_policy`: `"cpu"` (always CPU) or `"profile"` (inherits resolved hardware device & batch/AMP caps).
- `params`: Constructor keyword arguments forwarded to the model adapter.

### 4. `configs/scenario/*.yaml`

Defines `scenario_name`, `rq_id` (`RQ1`–`RQ6`), `metrics`, and scenario-specific sweeps:
- `rq1_effectiveness.yaml`: Statistical tests (`friedman`, `nemenyi`, `wilcoxon`) and ranking flags.
- `rq2_robustness.yaml`: `stressors` grids (`irrelevant_features.ratios`, `duplicate_features.factors`, `label_contamination.ratios`).
- `rq3_synthetic.yaml`: 4 synthetic outlier archetypes and plotting flags.
- `rq4_scalability.yaml`: Latency timing repeats, `psutil` RSS tracking, and `11_donors` sizes.
- `rq5_ablation_viz.yaml`: `k_neighbors_sweep`, `weight_schemes`, `include_lda_nograph`, `gamma_modes`, and visualization toggles.
- `rq6_metric_ablation.yaml`: Comparison of `1NN_Euclidean`, `1NN_Covariance`, `1NN_GlobalScatter`, and `SFF_OD` across irrelevant-feature ratios.

### 5. `configs/experiment/*.yaml`

Composable presets referencing `scenario_config`, `data_config`, and `model_configs`, plus optional `overrides` (or a `runs` map in `paper_rq1_to_rq6.yaml`).

---

## How to Read, Understand & Update Values Safely

### Filter Datasets Without Editing Full Pools
To run a quick subset of `classical_selected_19`, edit `selected_datasets` (or create a preset under `configs/experiment/`):

```yaml
overrides:
  data:
    selected_datasets: ["2_annthyroid", "6_cardio"]
    max_samples: 5000
```

### Switch Hardware Profile or Adjust GPU VRAM Budget
- Leave `hardware.active_profile: "auto"` in `configs/default.yaml` for portable cross-machine execution.
- Force a specific profile temporarily via environment variable:
  ```bash
  export SFF_HARDWARE_PROFILE=cpu_only
  ```
- Adjust `hardware.profiles.nvidia_cuda.max_deep_batch_size` or `vram_limit_gb` in `configs/default.yaml` if running deep baselines on larger or smaller VRAM cards.

### Tune Model Hyperparameters
Edit the detector's `params:` block in `configs/model/*.yaml`. Keep scientific changes consistent with your experiment notes and never put machine-specific absolute home paths into YAML files.

### Validate Changes Before Running Experiments
Run the schema validation tests after modifying any YAML file:

```bash
.venv/bin/pytest tests/infrastructure/test_configs_yaml_schema.py tests/infrastructure/test_hardware_and_config_loader.py
```

# Experimental Protocol, Statistical Pipeline & Isolated HPO

This document specifies the leakage-free evaluation protocol, unified quantile thresholding, non-parametric statistical tests, and isolated hyperparameter optimization configuration used across `SFF-OD` experiments.

---

## 1. Leakage-Free Cross-Validation & Preprocessing

All benchmark scenarios (`RQ1`–`RQ4`) share the protocol invariants defined in `configs/default.yaml`:

1. **Stratified K-Fold Splitting (`SklearnStratifiedSplitter`)**:
   - Datasets are partitioned into `n_splits: 5` stratified folds (`stratified: true`) using `base_seed: 42`.
   - Semi-supervised / one-class training protocol: models are fitted strictly on **nominal training samples** (`y_train == 0`) from the training split (except in `RQ2` `label_contamination` stress tests, where controlled anomaly ratios are intentionally injected into training data).
2. **Fit-on-Train-Only Preprocessing (`SklearnFoldPreprocessor`)**:
   - `fit_on_train_only: true` guarantees that `VarianceThreshold(threshold=0.0)` and the selected scaler (`StandardScaler` by default) are fitted **only** on `X_train` and then applied to `X_test`.
   - Supported scalers in `protocol.preprocessing.available_scalers`: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Normalizer`, `QuantileTransformer`, `MaxAbsScaler`.
   - Standalone models under `models/` never apply duplicate internal scalers.
3. **Deterministic vs. Stochastic Seed Policy**:
   - Deterministic detectors (`deterministic: true`) run once per fold with `base_seed: 42`.
   - Stochastic detectors (`deterministic: false`, e.g., `IForest` and deep baselines) iterate across `stochastic_seeds: [42, 43, 44, 45, 46]`.

---

## 2. Unified $(1 - \nu)$ Quantile Calibration

To compare binary classification metrics (`accuracy`, `mcc`, `f1`, `precision`, `recall`) fairly across detectors with incompatible raw score scales, `src/shared_helpers/quantile_calibration.py` applies a unified empirical threshold:

$$\tau = \operatorname{Quantile}_{1 - \nu}\!\left(s(\mathbf{X}_{\text{train}}^{\text{normal}})\right), \quad \nu = 0.1$$

- `compute_quantile_threshold(train_scores, calibration_nu)` computes $\tau$ strictly from nominal training scores (sanitizing `NaN`/`Inf` safely).
- `classify_by_threshold(test_scores, threshold)` predicts outlier (`1`) whenever `score > threshold` and normal (`0`) otherwise.
- Continuous ranking metrics (`aucroc`, `aucpr`) are computed directly from raw `decision_function` scores.

### Metric Scale Conventions
- `aucroc`, `aucpr`, `accuracy`, `f1`, `precision`, `recall`: `[0, 1]`
- `mcc` (Matthews Correlation Coefficient): `[-1, 1]`
- `time_train`, `time_test`, `time_total`: seconds
- `peak_memory_mb`, `memory_delta_mb`, `peak_memory_delta_mb`, `peak_vram_mb`: MiB

---

## 3. Non-Parametric Statistical Testing (`ScipyStatisticalAnalyzer`)

`src/infrastructure/tracking/statistical_analyzer.py` and `src/shared_helpers/stats_math.py` evaluate statistical significance across datasets on the complete model $\times$ dataset intersection (`extract_complete_matrix`):

- **Average Ranks**: Higher-is-better ranks computed per dataset for `aucpr`, `aucroc`, and `f1`.
- **Friedman Omnibus Test**: Checks whether model performance differs significantly across the benchmark pool ($\alpha = 0.05$).
- **Nemenyi Post-Hoc Critical Difference (CD)**: Computes the critical difference threshold rendered on CD diagrams (`RQ1` per metric, `RQ2` at maximum stress level, `RQ3` 2×2 grid across all four archetypes).
- **Holm-Bonferroni Adjusted Wilcoxon Signed-Rank Tests**: Pairwise comparisons against the reference model (`SFF_OD`), reporting raw $p$-value, Holm-adjusted $p$-value, significance flag, `wins / ties / losses`, and mean score difference.

---

## 4. Isolated Hyperparameter Optimization (`configs/hpo/`)

Hyperparameter search is strictly isolated from benchmark evaluation configs to prevent validation leakage:

- **Configuration (`configs/hpo/default_hpo.yaml`)**:
  - `isolated: true` — never merged by `src/shared_helpers/config_loader.py` into RQ1–RQ6 runs.
  - **Split**: Stratified `60%` train / `20%` validation / `20%` test (`random_state: 42`).
  - **Objective**: Maximize `pr_auc` (fallback `f1`) via Optuna TPE (`sampler: "tpe"`, `n_trials: 30`).
  - **Output Isolation**: Writes exclusively to `outputs/hpo/` (never `outputs/RQ1..RQ6/`).
- **Search Spaces (`configs/hpo/spaces/`)**:
  - `sff_od_space.yaml`: `k_neighbors` (`2..20`), `gamma` (`1e-5..1e-1` log), `metric` (`binary`, `heat`, `cosine`), `min_eigenvalue` (`1e-8..1e-4` log).
  - `classical_baselines_space.yaml` & `deep_baselines_space.yaml`: Corresponding search grids for classical and deep baselines.

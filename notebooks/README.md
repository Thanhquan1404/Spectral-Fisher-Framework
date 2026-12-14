# SFF-OD Cloud Notebooks (`notebooks/`)

Self-contained Jupyter notebooks for running **RQ1**, **RQ2**, and **RQ3** experiments on **Google Colab / Google Studio** with **Google Drive** data & checkpoint persistence.

## Files

- [`rq1_experiment.ipynb`](rq1_experiment.ipynb) — RQ1 Effectiveness Benchmark (`scripts/run_rq1.py`)
- [`rq2_experiment.ipynb`](rq2_experiment.ipynb) — RQ2 Robustness & Contamination Benchmark (`scripts/run_rq2.py`) with `--resume` support
- [`rq3_experiment.ipynb`](rq3_experiment.ipynb) — RQ3 Synthetic Outlier Archetypes Benchmark (`scripts/run_rq3.py`) with Colab Pro T4/L4/A100 auto-tuning & `--resume` support
- [`rq4_experiment.ipynb`](rq4_experiment.ipynb) — RQ4 Efficiency (`rq4_efficiency_19`/`47`) & `11_donors` 10k–500k Scalability (`scripts/run_rq4.py`) with Adaptive Hybrid physical-core isolation (`1` thread/model, `W` workers for $N \le 25\text{k}$, strict `W=1` for $N \ge 50\text{k}$, concurrent 1-GPU lane), 3-phase Loading/Fit/Predict RAM tracking, startup drift calibration, 47-dataset distribution plots, and `--resume` support

---

## 1. Prepare Google Drive

Upload your datasets (and optionally a copy of this repository) to Google Drive with the following layout:

```text
MyDrive/SFF-OD/
├── adbench/                         # Upload ADBench datasets (e.g. Classical/*.npz)
├── outputs/                         # Auto-created; stores CSVs, figures, and RQ2 checkpoints
├── logs/                            # Auto-created; stores .log files and progress_state.json
└── Spectral-Fisher-Framework/       # Optional if loading code from Drive instead of git clone
```

If you are resuming an interrupted local RQ2 run (for example `outputs/RQ2_full_47/RQ2/rq2_deep_irrelevant`), upload that `run_id` folder (including its `checkpoints/*.jsonl` files) into `MyDrive/SFF-OD/outputs/RQ2/<run_id>/`.

---

## 2. Upload & Configure on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/rq1_experiment.ipynb` or `notebooks/rq2_experiment.ipynb`.
2. Select a Cloud GPU runtime: **Runtime → Change runtime type → GPU** (T4 16 GB, L4 24 GB, or A100 40/80 GB).
3. In **Cell 2 (Drive Mount & Symlinks)**:
   - Keep `USE_COLAB_DRIVE = True` and verify `DRIVE_DATA_DIR`, `DRIVE_OUTPUTS_DIR`, and `DRIVE_LOGS_DIR`.
   - Choose `REPO_SOURCE = "drive"` (if you uploaded the repo to Drive) or `"git_clone"` (defaults to `GIT_BRANCH = "experiment/research_question_2_noise_stress"`).
   - The notebook symlinks `adbench/`, `outputs/`, and `logs/` inside the runtime directly to Google Drive so every checkpoint unit is saved persistently as it completes.
4. In **Cell 4 (Model & Experiment Configuration)**:
   - **CPU Smoke Test (`CPU_SMOKE_TEST = True`)**: Runs a fast Standard CPU verification (`--hardware cpu_only --processors 2`, `SFF_OD IForest`, `max_samples=500`, `n_splits=2`, `seeds=42`) before switching to GPU. Set `CPU_SMOKE_TEST = False` for full GPU runs.
   - **Manual model selection**: Set `MODELS` to a space/comma-separated list (e.g. `"DRLAD NeuTraL_AD DeepSVDD AutoEncoder LUNAR DIF"`) or `"ALL"` to run every model in the preset.
   - **Sample cap (`MAX_SAMPLES`)**:
     - Use `0` for full datasets on high-VRAM Cloud GPUs.
     - Use `10000` if resuming an existing local run that was created with `--max-samples 10000`.
   - **Resuming after Colab disconnect (RQ2)**: Keep `RUN_ID` fixed to your run folder name and set `RESUME = True` (`--resume`). Already-completed datasets are fast-skipped before loading `.npz` files.
5. In **Cell 6 (Inspect & Retrieve Results)**:
   - Verifies `logs/progress_state.json`, output CSVs, and RQ2 `checkpoints/*_units.jsonl`, and packages `outputs/` + `logs/` into a `.tar.gz` archive (set `DOWNLOAD_ARCHIVE = True` if running without Google Drive).

---

## 3. Colab vs. Local-to-Cloud Connection Note

- **Google Colab**: PyTorch running on a local Windows PC cannot tunnel CUDA kernels over the internet to execute on a Colab GPU (`Connect to a local runtime` runs Colab's UI on your local machine, not the reverse). Run these notebooks directly inside Colab in your browser.
- **GCP Compute Engine / Vertex AI Workbench**: If you provision a GCP GPU VM under your Google account, you can connect **VS Code Remote-SSH** from your local machine directly to the VM and run `scripts/run_rq1.py` / `scripts/run_rq2.py` from your local editor.

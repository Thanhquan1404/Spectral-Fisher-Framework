# Environment Setup (`set-up/`)

Cross-platform bootstrap scripts managed with **`uv`** and `pyproject.toml`. Each script creates a local `.venv` (Python 3.11 by default), installs project and dev dependencies, configures accelerator support when available, and validates the environment via `verify_env.py`.

## Setup by Operating System & Hardware Resource

| OS | Hardware Resource | Command |
| --- | --- | --- |
| **macOS** | CPU / Apple Silicon MPS | `bash set-up/setup_macos.sh` |
| **Linux** | CPU-only | `bash set-up/setup_linux.sh` |
| **Linux** | NVIDIA CUDA GPU | `bash set-up/setup_linux.sh --cuda cu124` |
| **Windows (PowerShell)** | NVIDIA CUDA GPU | `powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1` |
| **Windows (PowerShell)** | CPU-only fallback | `powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1 -CpuOnly` |
| **Windows (CMD)** | NVIDIA CUDA GPU | `set-up\setup_windows_cuda.cmd` |

### Changing CUDA Wheel Version on Windows / Linux

Pass a PyTorch wheel tag (`cu124` default, or `cu121` / `cu118` to match your installed NVIDIA driver):

- **PowerShell**: `powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1 -CudaTag cu121`
- **CMD**: `set-up\setup_windows_cuda.cmd cu121`
- **Linux**: `bash set-up/setup_linux.sh --cuda cu121`

## Environment Verification

Run the non-destructive diagnostic check at any time without modifying packages:

```bash
# macOS / Linux
.venv/bin/python set-up/verify_env.py

# Windows
.venv\Scripts\python.exe set-up\verify_env.py
```

Flags:
- `--json`: emit machine-readable JSON output.
- `--strict`: exit non-zero if any required core dependency is missing or the tensor smoke test fails.

## Runtime Resource Mapping (`configs/default.yaml`)

- **Spectral & Classical Models** (`SFF_OD`, `DVM_AD`, `KNFST`, `PCA`, `OCSVM`, `KNN`, `IForest`, `LOF`, `ECOD`, `COPOD`) always run on **CPU**.
- **Deep Learning Baselines** (`DRLAD`, `NeuTraL_AD`, `DeepSVDD`, `AutoEncoder`, `LUNAR`, `DIF`) bind to the active hardware profile resolved automatically from your environment (`cpu_only`, `apple_silicon_mps`, or `nvidia_cuda`).
- For **NVIDIA CUDA GPUs with limited VRAM** (default budget `8.0 GB` in `configs/default.yaml`, or `5.2 GB` via the `nvidia_cuda_6gb` profile), automatic mixed precision (`amp_enabled: true`), capped deep batch sizes (`max_deep_batch_size: 128` or `256`), per-fold cache eviction, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` prevent out-of-memory errors and memory fragmentation.
- Windows benchmark runs can be executed directly using `scripts\run_windows_experiment.cmd` (or `.ps1`), which automatically configures UTF-8 console output and GPU allocator flags.
- For **Apple Silicon MPS**, export `PYTORCH_ENABLE_MPS_FALLBACK=1` if a PyTorch layer operator requires CPU fallback.

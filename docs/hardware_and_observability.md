# Hardware Governance, Isolation & Live Observability

This guide explains how the benchmark suite resolves compute profiles across CPU, Apple Silicon MPS, and NVIDIA CUDA, enforces thermal/memory tripwires, isolates RQ4 workloads, and streams live progress across two terminals.

---

## 1. Hardware Profiles & Device Policy (`configs/default.yaml`)

Hardware detection lives in `src/shared_helpers/hardware_resolver.py` and selects a `HardwareProfile` in priority order:

1. Explicit CLI `--hardware <profile>`
2. Environment variable `SFF_HARDWARE_PROFILE=<profile>`
3. `hardware.active_profile` in `configs/default.yaml` (default `"auto"`, probing CUDA -> Apple MPS -> CPU)

### Built-in Profiles

| Profile | Device | `vram_limit_gb` | `amp_enabled` | `max_deep_batch_size` | `max_batched_models` | Typical Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cpu_only` | `cpu` | `null` | `false` | `256` | — | CPU-only servers / CI |
| `apple_silicon_mps` | `mps` | `null` | `false` | `128` | — | Apple Silicon Macs (`mps_fallback_to_cpu: true`) |
| `nvidia_cuda` | `cuda:0` | `8.0` | `true` | `256` | — | Standard 8 GB desktop CUDA GPUs |
| `nvidia_cuda_6gb` | `cuda:0` | `5.2` | `true` | `128` | `5` | 6 GB VRAM cards (e.g., GTX 1660 / RTX 2060) |
| `nvidia_cuda_t4` | `cuda:0` | `14.5` | `true` | `512` | `40` | Cloud T4 (16 GB VRAM) |
| `nvidia_cuda_l4` | `cuda:0` | `21.5` | `true` | `1024` | `64` | Cloud L4 (24 GB VRAM, `allow_tf32: true`) |
| `nvidia_cuda_a100` | `cuda:0` | `null` | `true` | `2048` | `100` | Cloud A100 (40/80 GB VRAM, `allow_tf32: true`) |

### Device Policy Enforcement
With `hardware.classical_models_force_cpu: true`, detectors with `device_policy: "cpu"` (`SFF_OD*`, `DVM_AD`, `KNFST`, `PCA`, `OCSVM`, `KNN`, `IForest`, `LOF`, `ECOD`, `COPOD`) always execute on CPU, while deep learning detectors (`device_policy: "profile"`) bind to the active CUDA/MPS/CPU profile.

---

## 2. Two-Tier Hardware Governor & Safety Tripwires

`HardwareGovernor` (`src/infrastructure/tracking/hardware_governor.py`) and `HardwareTelemetryTracker` (`src/infrastructure/tracking/hardware_telemetry_tracker.py`) enforce a configurable resource ceiling (default `--max-hw-pct 90.0`):

- **CPU & Thread Governance**: Caps BLAS/OpenMP threads and enforces `cpu_thread_cap_pct` to keep host machines responsive.
- **Host RAM Tripwire (`MemoryPressureExceededException`)**: Monitors system memory pressure against `ram_limit_pct` (90%).
- **GPU Thermal Tripwires (`ThermalThresholdExceededException`)**: Monitors GPU temperature against soft (`83.0°C`) and hard (`95.0–100.0°C`) limits.
- **VRAM Estimation & Periodic Cache Eviction (`GpuPressureExceededException`)**: `estimate_batched_unit_vram_mb` estimates per-unit parameter/optimizer/activation VRAM for Host-RAM mini-batch streaming and triggers `clear_cuda_cache_every_n_units` eviction.

---

## 3. Batched GPU Execution (RQ1–RQ3) vs. Strict Isolation (RQ4)

### Batched Deep Runner (`BatchedGpuDeepRunner`)
For **RQ1–RQ3**, `src/infrastructure/models/batched_gpu_deep_runner.py` packs up to `M` parallel `(fold, seed)` units for `DRLAD`, `NeuTraL_AD`, `DeepSVDD`, and `AutoEncoder` along a leading batch dimension using PyTorch BMM and Fused Adam, keeping datasets deduplicated in Host RAM and optionally using CUDA Graphs (`use_cuda_graphs: true`).

### RQ4 Adaptive Hybrid Isolation (`IsolatedUnitRunner`)
In **RQ4**, `configs/scenario/rq4_scalability.yaml` sets `disable_batched_gpu: true` so every model's latency, throughput, and memory footprint are measured without cross-model batching distortion via `src/infrastructure/models/isolated_unit_runner.py`:

1. **Subprocess Isolation (`isolate_subprocess_min_samples: 1`)**: Runs units inside clean spawned workers with `1` thread per CPU model (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`).
2. **Disjoint Physical-Core Pinning (`resolve_physical_core_ids`)**:
   - For `N <= parallel_max_samples` (`25,000`), runs `W` CPU workers pinned to disjoint physical cores alongside a concurrent 1-model GPU lane (`concurrent_gpu_lane: true`).
   - For `N >= 50,000`, switches strictly to `W = 1` serial CPU execution to eliminate memory-bandwidth contention.
3. **Startup Drift Calibration (`calibrate_parallel: true`)**: Compares `W = 1` vs. parallel `W` timing on startup; if drift exceeds `calibration_max_drift_pct` (`15.0%`), automatically steps `W` down.
4. **3-Phase Memory Polling**: Samples RSS at `rss_poll_interval_ms: 15.0` across **Loading**, **Fit**, and **Predict** phases, plus CUDA peak allocated VRAM for deep models, recycling persistent workers when post-GC RSS drifts above `heap_drift_recycle_mb` (`64.0 MB`).
5. **OOM / Timeout Guards**: Applies `fit_timeout_sec` (`1800.0s`) and `predict_timeout_sec` (`900.0s`) and skips larger `11_donors` sizes for a model once it hits `OOM` or `TIMEOUT` (`skip_larger_on_failure: true`).

---

## 4. Two-Terminal Live Observability

```mermaid
flowchart LR
    Runner["Terminal 1: scripts/run_rq*.py"] --> Monitor["TwoChannelProgressMonitor"]
    Monitor -->|"Channel 1"| Log["logs/rq*_<run_id>.log (Structured color logs)"]
    Monitor -->|"Channel 2 (atomic write)"| Snap["logs/progress_state.json"]
    Snap -->|"Polled at refresh_hz=4.0"| Dash["Terminal 2: scripts/run_dashboard.py (Rich TUI)"]
```

- **Channel 1 (`StructuredTerminalLogger`)**: Streams timestamped unit status, timings, and errors to stdout and `logs/rq*_<run_id>.log`.
- **Channel 2 (`JsonProgressSnapshotStore` + `RichDashboard`)**: Atomically updates `logs/progress_state.json` and renders live completion bars, lifecycle badges (`WAITING`, `INITIALIZING`, `RUNNING`, `STALE`, `COMPLETED`, `FAILED`, `INTERRUPTED`), and stacked two-line `SFF_OD` vs. highest-baseline comparison tables configured in `configs/external/dashboard.yaml` (`visible_metrics`, `ranking_metric: "aucpr"`, `max_datasets_shown: 10`).
- **Final Archiving**: On completion, `progress_state.json` is archived inside `outputs/<RQ>/<run_id>/` unless `--no-archive` is passed.

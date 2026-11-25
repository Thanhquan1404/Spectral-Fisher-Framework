@echo off
REM SFF-OD Benchmark Runner for Windows (NVIDIA CUDA 6GB VRAM & CPU optimization)
setlocal enabledelayedexpansion

chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "SFF_HARDWARE_PROFILE=nvidia_cuda_6gb"
set "CUDA_VISIBLE_DEVICES=0"

if defined NUMBER_OF_PROCESSORS (
    set "OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%"
    set "MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%"
)

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment Python not found at %PYTHON_EXE%
    echo Please run set-up\setup_windows_cuda.cmd first to initialize the environment.
    exit /b 1
)

where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    echo =======================================================================
    echo  Detected GPU Hardware:
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
    echo  Hardware Profile: %SFF_HARDWARE_PROFILE% ^(VRAM limit: 5.2 GB, AMP: FP16^)
    echo =======================================================================
) else (
    echo [WARN] nvidia-smi not detected on PATH. Ensure NVIDIA drivers are installed.
)

set "MODE=%~1"
if "%MODE%"=="" set "MODE=rq1"
shift

set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto args_done
set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto collect_args
:args_done

if /i "%MODE%"=="rq1" (
    echo [RUN] Launching RQ1 Effectiveness Benchmark ^(19 Selected Datasets^)...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq1.py" --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_selected_19 !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="rq1_47" (
    echo [RUN] Launching RQ1 Complete Benchmark ^(47 Datasets^)...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq1.py" --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_all_47 !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="rq2" (
    echo [RUN] Launching RQ2 Robustness Benchmark ^(19 Datasets, Noise Stress^)...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq2.py" --preset experiment/paper_rq1_to_rq6.yaml --run-name rq2_selected_19 !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="rq2_47" (
    echo [RUN] Launching RQ2 Complete Benchmark ^(47 Datasets, Noise Stress^)...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq2.py" --preset experiment/paper_rq1_to_rq6.yaml --run-name rq2_all_47 !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="deep_gpu" (
    echo [RUN] Launching Deep Baselines GPU Benchmark ^(CUDA FP16 AMP^)...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq1.py" --preset experiment/deep_baselines_gpu.yaml !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="dashboard" (
    echo [RUN] Launching Terminal 2 Live Rich Dashboard...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_dashboard.py" !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

if /i "%MODE%"=="smoke" (
    echo [RUN] Launching Quick Smoke Verification...
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_rq1.py" --preset experiment/quick_smoke.yaml --models SFF_OD DRLAD --datasets 14_glass --n-splits 2 !EXTRA_ARGS!
    exit /b !ERRORLEVEL!
)

echo [ERROR] Unknown mode '%MODE%'. Supported modes:
echo   rq1      - Run RQ1 benchmark on 19 selected datasets
echo   rq1_47   - Run RQ1 benchmark on all 47 classical datasets
echo   rq2      - Run RQ2 robustness benchmark on 19 datasets
echo   rq2_47   - Run RQ2 robustness benchmark on all 47 datasets
echo   deep_gpu - Run deep baselines benchmark with CUDA acceleration
echo   dashboard- Launch Live Dashboard in Terminal 2
echo   smoke    - Run quick 2-fold smoke verification
exit /b 1
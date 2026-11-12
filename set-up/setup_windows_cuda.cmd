@echo off
REM Setup script for Windows Command Prompt (CMD) with NVIDIA CUDA GPU support.
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"

set "CUDA_TAG=%~1"
if "%CUDA_TAG%"=="" set "CUDA_TAG=cu124"

set "PYTHON_VERSION=%SFF_PYTHON_VERSION%"
if "%PYTHON_VERSION%"=="" set "PYTHON_VERSION=3.11"

echo === SFF-OD Windows CUDA Setup (CMD) ===
echo Repository root: %REPO_ROOT%
echo CUDA wheel tag : %CUDA_TAG%

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] nvidia-smi not found on PATH. Ensure NVIDIA drivers are installed before running CUDA workloads.
) else (
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
)

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

where uv >nul 2>&1
if errorlevel 1 (
    echo Installing uv package manager...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 exit /b 1
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

pushd "%REPO_ROOT%" || exit /b 1

echo Ensuring Python %PYTHON_VERSION% is available via uv...
uv python install %PYTHON_VERSION%
if errorlevel 1 (
    popd
    exit /b 1
)

echo Syncing dependencies (core + dev) into .venv...
uv sync --python %PYTHON_VERSION% --extra dev
if errorlevel 1 (
    popd
    exit /b 1
)

echo Installing CUDA-enabled PyTorch wheel (%CUDA_TAG%)...
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/%CUDA_TAG%
if errorlevel 1 (
    popd
    exit /b 1
)

set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
"%REPO_ROOT%\.venv\Scripts\python.exe" "%REPO_ROOT%\set-up\verify_env.py" --strict
set "VERIFY_EXIT=%ERRORLEVEL%"

popd
if not "%VERIFY_EXIT%"=="0" (
    echo [ERROR] Environment verification failed.
    exit /b %VERIFY_EXIT%
)

echo === Windows CUDA setup complete ===
exit /b 0

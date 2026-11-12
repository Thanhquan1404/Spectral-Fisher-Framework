<#
.SYNOPSIS
    Setup script for Windows with NVIDIA CUDA GPU support (or -CpuOnly fallback).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1 -CudaTag cu121
#>
param(
    [string]$CudaTag = "cu124",
    [string]$PythonVersion = "3.11",
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path

Write-Host "=== SFF-OD Windows Setup ===" -ForegroundColor Cyan
Write-Host "Repository root: $RepoRoot"

if (-not $CpuOnly) {
    $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($null -eq $nvidiaSmi) {
        Write-Warning "nvidia-smi was not found on PATH. Ensure NVIDIA GPU drivers are installed, or re-run with -CpuOnly."
    } else {
        Write-Host "Detected NVIDIA GPU driver:" -ForegroundColor Green
        & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    }
}

$uvLocalBin = Join-Path $env:USERPROFILE ".local\bin"
$uvCargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
$env:PATH = "$uvLocalBin;$uvCargoBin;$env:PATH"

if ($null -eq (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv package manager..." -ForegroundColor Yellow
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:PATH = "$uvLocalBin;$uvCargoBin;$env:PATH"
}

Push-Location $RepoRoot
try {
    Write-Host "Ensuring Python $PythonVersion is available via uv..."
    uv python install $PythonVersion
    if ($LASTEXITCODE -ne 0) { throw "uv python install failed with exit code $LASTEXITCODE" }

    Write-Host "Syncing dependencies (core + dev) into .venv..."
    uv sync --python $PythonVersion --extra dev
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }

    if (-not $CpuOnly) {
        $cudaIndex = "https://download.pytorch.org/whl/$CudaTag"
        Write-Host "Installing CUDA-enabled PyTorch wheel from $cudaIndex..." -ForegroundColor Cyan
        uv pip install --reinstall torch --index-url $cudaIndex
        if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch installation failed with exit code $LASTEXITCODE" }

        $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
        Write-Host "Configured PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for VRAM-constrained GPUs."
    }

    $venvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    & $venvPython (Join-Path $ScriptDir "verify_env.py") --strict
    if ($LASTEXITCODE -ne 0) { throw "Environment verification failed with exit code $LASTEXITCODE" }

    Write-Host "=== Windows setup complete ===" -ForegroundColor Green
}
finally {
    Pop-Location
}

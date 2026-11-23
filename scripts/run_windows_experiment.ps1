<#
.SYNOPSIS
    SFF-OD Benchmark Runner for Windows (NVIDIA CUDA 6GB VRAM & CPU optimization).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\run_windows_experiment.ps1 -Mode rq1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\run_windows_experiment.ps1 -Mode rq2 -RunName rq2_selected_19
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\run_windows_experiment.ps1 -Mode deep_gpu
#>
param(
    [ValidateSet("rq1", "rq1_47", "rq2", "rq2_47", "deep_gpu", "dashboard", "smoke")]
    [string]$Mode = "rq1",
    [string]$RunName = "",
    [string]$Models = "",
    [string]$Datasets = "",
    [string]$Evolution = "",
    [string]$Stressor = "",
    [string[]]$NoiseLevels = @(),
    [switch]$NoFigures,
    [switch]$FailFast
)

$ErrorActionPreference = "Stop"

# UTF-8 console output for Rich TUI symbols
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

# 6GB VRAM CUDA & Allocator Optimization
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:SFF_HARDWARE_PROFILE = "nvidia_cuda_6gb"
$env:CUDA_VISIBLE_DEVICES = "0"

if ($env:NUMBER_OF_PROCESSORS) {
    $env:OMP_NUM_THREADS = $env:NUMBER_OF_PROCESSORS
    $env:MKL_NUM_THREADS = $env:NUMBER_OF_PROCESSORS
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment Python not found at $PythonExe. Run set-up\setup_windows_cuda.ps1 first."
    exit 1
}

$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    Write-Host "=======================================================================" -ForegroundColor Cyan
    Write-Host " Detected GPU Hardware:" -ForegroundColor Green
    & nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
    Write-Host " Hardware Profile: $env:SFF_HARDWARE_PROFILE (VRAM limit: 5.2 GB, AMP: FP16)" -ForegroundColor Cyan
    Write-Host "=======================================================================" -ForegroundColor Cyan
} else {
    Write-Warning "nvidia-smi not detected on PATH. Ensure NVIDIA GPU drivers are installed."
}

$extraArgs = @()
if ($Models) { $extraArgs += @("--models") + $Models.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries) }
if ($Datasets) { $extraArgs += @("--datasets") + $Datasets.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries) }
if ($Evolution) { $extraArgs += @("--evolution", $Evolution) }
if ($Stressor) { $extraArgs += @("--stressor", $Stressor) }
if ($NoiseLevels.Count -gt 0) { $extraArgs += @("--noise-levels") + $NoiseLevels }
if ($NoFigures) { $extraArgs += "--no-figures" }
if ($FailFast) { $extraArgs += "--fail-fast" }

switch ($Mode) {
    "rq1" {
        $run = if ($RunName) { $RunName } else { "rq1_selected_19" }
        Write-Host "[RUN] Launching RQ1 Effectiveness Benchmark ($run)..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq1.py") --preset experiment/paper_rq1_to_rq6.yaml --run-name $run @extraArgs
    }
    "rq1_47" {
        Write-Host "[RUN] Launching RQ1 Complete Benchmark (rq1_all_47)..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq1.py") --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_all_47 @extraArgs
    }
    "rq2" {
        $run = if ($RunName) { $RunName } else { "rq2_selected_19" }
        Write-Host "[RUN] Launching RQ2 Robustness Benchmark ($run)..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq2.py") --preset experiment/paper_rq1_to_rq6.yaml --run-name $run @extraArgs
    }
    "rq2_47" {
        Write-Host "[RUN] Launching RQ2 Complete Benchmark (rq2_all_47)..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq2.py") --preset experiment/paper_rq1_to_rq6.yaml --run-name rq2_all_47 @extraArgs
    }
    "deep_gpu" {
        Write-Host "[RUN] Launching Deep Baselines GPU Benchmark (CUDA FP16 AMP)..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq1.py") --preset experiment/deep_baselines_gpu.yaml @extraArgs
    }
    "dashboard" {
        Write-Host "[RUN] Launching Terminal 2 Live Rich Dashboard..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_dashboard.py") @extraArgs
    }
    "smoke" {
        Write-Host "[RUN] Launching Quick Smoke Verification..." -ForegroundColor Cyan
        & $PythonExe (Join-Path $RepoRoot "scripts\run_rq1.py") --preset experiment/quick_smoke.yaml --models SFF_OD DRLAD --datasets 14_glass --n-splits 2 @extraArgs
    }
}

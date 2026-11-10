# ==============================================================================
# SFF-OD Automated Environment Setup for Windows (PowerShell)
# ==============================================================================
$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Starting SFF-OD Environment Setup (Windows / NVIDIA CUDA)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Detect Python
$pythonCmd = $null
foreach ($cmd in @("python", "py -3.11", "py -3.10")) {
    try {
        $ver = & $cmd.Split()[0] ($cmd.Split()[1..($cmd.Split().Length-1)]) -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($ver -eq "3.10" -or $ver -eq "3.11") {
            $pythonCmd = $cmd
            break
        }
    } catch {}
}

if ($null -eq $pythonCmd) {
    Write-Host "[-] Python 3.10 or 3.11 not found! Please install from python.org or via winget: 'winget install Python.Python.3.11'" -ForegroundColor Red
    Exit 1
}
Write-Host "[+] Using Python command: $pythonCmd" -ForegroundColor Green

# 2. Create Virtual Environment
$venvPath = ".venv"
if (-Not (Test-Path $venvPath)) {
    Write-Host "[+] Initializing virtual environment at $venvPath..." -ForegroundColor Green
    Invoke-Expression "$pythonCmd -m venv $venvPath"
}

# 3. Activate Virtual Environment
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
& $activateScript
python -m pip install --upgrade pip setuptools wheel

# 4. Detect NVIDIA CUDA GPU
$hasCuda = $false
try {
    $smi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($smi) {
        $gpuInfo = nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
        Write-Host "[+] NVIDIA GPU Detected: $gpuInfo" -ForegroundColor Green
        $hasCuda = $true
    }
} catch {}

# 5. Install Dependencies
Write-Host "[+] Installing core libraries..." -ForegroundColor Green
pip install numpy scipy scikit-learn pandas copulas rich pyyaml psutil pynvml jinja2 fastapi uvicorn websockets matplotlib

if ($hasCuda) {
    Write-Host "[+] Installing PyTorch with CUDA 12.1 acceleration..." -ForegroundColor Green
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
} else {
    Write-Host "[!] No NVIDIA GPU found. Installing CPU PyTorch build..." -ForegroundColor Yellow
    pip install torch torchvision torchaudio
}

# 6. Verify PyTorch CUDA Binding
python -c "
import torch
print('----------------------------------------------------------')
print(f'PyTorch Version : {torch.__version__}')
cuda_avail = torch.cuda.is_available()
if cuda_avail:
    print(f'CUDA Accelerated: YES (Device: {torch.cuda.get_device_name(0)})')
    print(f'VRAM Total      : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB')
else:
    print('CUDA Accelerated: NO (Running in CPU mode)')
print('----------------------------------------------------------')
"

Write-Host "[✓] Windows environment setup complete!" -ForegroundColor Green
Write-Host "    Activate anytime using: .\.venv\Scripts\Activate.ps1" -ForegroundColor Gray

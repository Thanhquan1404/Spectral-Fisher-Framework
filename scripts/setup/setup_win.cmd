@echo off
REM ==============================================================================
REM SFF-OD Automated Environment Setup for Windows (Command Prompt)
REM ==============================================================================
echo ==========================================================
echo  Starting SFF-OD Environment Setup (Windows CMD)
echo ==========================================================

where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [-] Python is not found in PATH. Please install Python 3.10 or 3.11.
    exit /b 1
)

if not exist ".venv" (
    echo [+] Creating virtual environment .venv...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel

echo [+] Installing core dependencies...
pip install numpy scipy scikit-learn pandas copulas rich pyyaml psutil pynvml jinja2 fastapi uvicorn websockets matplotlib

where nvidia-smi >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [+] NVIDIA GPU detected. Installing CUDA 12.1 PyTorch...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
) else (
    echo [!] No NVIDIA GPU detected. Installing CPU PyTorch...
    pip install torch torchvision torchaudio
)

echo [+] Validating installation...
python -c "import torch; print(f'PyTorch {torch.__version__} | CUDA Available: {torch.cuda.is_available()}')"
echo [✓] Setup completed successfully!

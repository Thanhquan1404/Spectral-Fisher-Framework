#!/usr/bin/env bash
# ==============================================================================
# SFF-OD Automated Environment Setup for macOS
# ==============================================================================
set -euo pipefail

echo "=========================================================="
echo " Starting SFF-OD Environment Setup (macOS)"
echo "=========================================================="

# 1. Detect Python Version
PYTHON_CMD=""
for cmd in python3.11 python3.10 python3; do
    if command -v "$cmd" &>/dev/null; then
        PY_VER=$("$cmd" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        if [[ "$PY_VER" == "3.10" || "$PY_VER" == "3.11" ]]; then
            PYTHON_CMD="$cmd"
            break
        fi
    fi
done

if [[ -z "$PYTHON_CMD" ]]; then
    echo "[-] Python 3.10 or 3.11 is required. Please install via Homebrew: 'brew install python@3.11'"
    exit 1
fi
echo "[+] Detected compatible Python: $PYTHON_CMD ($PY_VER)"

# 2. Virtual Environment Initialization
VENV_DIR=".venv"
if [[ ! -d "$VENV_DIR" ]]; then
    echo "[+] Creating virtual environment at $VENV_DIR..."
    "$PYTHON_CMD" -m venv "$VENV_DIR"
fi

# 3. Activate Virtual Environment
source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

# 4. Install Dependencies
echo "[+] Installing core scientific & anomaly detection dependencies..."
pip install numpy scipy scikit-learn pandas copulas rich pyyaml psutil jinja2 fastapi uvicorn websockets matplotlib

echo "[+] Installing PyTorch for macOS (MPS/CPU)..."
pip install torch torchvision torchaudio

# 5. Hardware Diagnostics
python -c "
import torch
print('----------------------------------------------------------')
print(f'PyTorch Version : {torch.__version__}')
mps_avail = torch.backends.mps.is_available()
print(f'Apple MPS Status: {\"AVAILABLE (Hardware Accelerated)\" if mps_avail else \"NOT AVAILABLE (Using Multi-threaded CPU)\"}')
print('----------------------------------------------------------')
"

echo "[✓] macOS environment successfully configured!"
echo "    Activate anytime using: source .venv/bin/activate"

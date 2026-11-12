#!/usr/bin/env bash
# Setup script for macOS (CPU and Apple Silicon MPS).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_VERSION="${SFF_PYTHON_VERSION:-3.11}"

echo "=== SFF-OD macOS Setup (CPU / Apple MPS) ==="
echo "Repository root: ${REPO_ROOT}"

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

cd "${REPO_ROOT}"
echo "Ensuring Python ${PYTHON_VERSION} is available via uv..."
uv python install "${PYTHON_VERSION}"

echo "Syncing dependencies (core + dev) into .venv..."
uv sync --python "${PYTHON_VERSION}" --extra dev

echo ""
echo "Tip: For PyTorch ops not yet implemented on Apple Metal (MPS), set:"
echo "  export PYTORCH_ENABLE_MPS_FALLBACK=1"
echo ""

.venv/bin/python set-up/verify_env.py --strict
echo "=== macOS setup complete ==="

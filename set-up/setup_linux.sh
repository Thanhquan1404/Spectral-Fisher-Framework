#!/usr/bin/env bash
# Setup script for Linux (CPU by default, or NVIDIA CUDA via --cuda <tag>).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_VERSION="${SFF_PYTHON_VERSION:-3.11}"
CUDA_TAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda)
            if [[ $# -lt 2 ]]; then
                echo "Error: --cuda requires a wheel index tag (e.g., cu124, cu121)." >&2
                exit 2
            fi
            CUDA_TAG="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--cuda <cu124|cu121|cu118>]" >&2
            exit 2
            ;;
    esac
done

echo "=== SFF-OD Linux Setup ==="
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

if [[ -n "${CUDA_TAG}" ]]; then
    echo "Installing CUDA-enabled PyTorch wheel (${CUDA_TAG})..."
    uv pip install --reinstall torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
fi

.venv/bin/python set-up/verify_env.py --strict
echo "=== Linux setup complete ==="

#!/usr/bin/env bash
# Install CUDA extensions for MVD-diffusion on Ubuntu 22.04 + RTX 4090.
# Adjust CUDA_HOME if needed.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Log everything (including compiler errors) to a timestamped file for debugging.
LOG_FILE="$PROJECT_ROOT/install_extensions_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

# Detect CUDA_HOME if not set
if [ -z "$CUDA_HOME" ]; then
    if [ -d "/usr/local/cuda" ]; then
        export CUDA_HOME=/usr/local/cuda
    elif [ -d "/usr/local/cuda-12.1" ]; then
        export CUDA_HOME=/usr/local/cuda-12.1
    elif [ -d "/usr/local/cuda-11.8" ]; then
        export CUDA_HOME=/usr/local/cuda-11.8
    else
        echo "CUDA_HOME not set and /usr/local/cuda not found. Please set CUDA_HOME."
        exit 1
    fi
fi

echo "Using CUDA_HOME=$CUDA_HOME"
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Install PyTorchEMD
echo "Installing PyTorchEMD..."
cd "$PROJECT_ROOT/metrics/PyTorchEMD"
python setup.py install

# ChamferDistancePytorch is JIT-compiled on first use, no explicit install needed,
# but we can pre-build it here to catch errors early.
echo "Pre-compiling ChamferDistancePytorch CUDA extension..."
cd "$PROJECT_ROOT"
python -c "from metrics.ChamferDistancePytorch.chamfer3D.dist_chamfer_3D import chamfer_3DDist; _ = chamfer_3DDist()"

echo "All CUDA extensions installed successfully."

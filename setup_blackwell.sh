#!/bin/bash
# Setup script for GEN3C with Blackwell GPU support
# This script sets the necessary environment variables for building CUDA extensions
# with support for NVIDIA Blackwell architecture (compute capability 10.0)

echo "=========================================="
echo "GEN3C Blackwell GPU Setup"
echo "=========================================="

# Set CUDA architecture to include Blackwell (sm_100)
# Also include common older architectures for compatibility
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0"
export TCNN_CUDA_ARCHITECTURES="75;80;86;89;90;100"
export CMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;100"

# Force CUDA 12.8+ compatibility
export CUDA_HOME=$CONDA_PREFIX
export CUDACXX=$CONDA_PREFIX/bin/nvcc

# Add cuDNN library path for transformer-engine
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

echo "CUDA Architecture List: $TORCH_CUDA_ARCH_LIST"
echo "TCNN CUDA Architectures: $TCNN_CUDA_ARCHITECTURES"
echo "CMAKE CUDA Architectures: $CMAKE_CUDA_ARCHITECTURES"
echo "CUDA_HOME: $CUDA_HOME"
echo ""

# Check CUDA version
if [ -f "$CONDA_PREFIX/bin/nvcc" ]; then
    echo "CUDA Compiler version:"
    $CONDA_PREFIX/bin/nvcc --version | grep "release"
    echo ""
fi

# Note about Blackwell support
echo "Note: Blackwell GPUs (RTX Blackwell series) require:"
echo "  - CUDA 12.8 or newer"
echo "  - PyTorch 2.7.1 or newer"
echo "  - Compute capability 10.0 (sm_100)"
echo ""
echo "This environment is configured to build with Blackwell support."
echo "=========================================="

#!/bin/bash
# =============================================================================
# TripoSR Installation Script — Run on GCP VM (hunyuan3d-vm)
# =============================================================================
DIR="/home/Administrateur/Hunyuan3D-2.1"
PYTHON="/opt/conda/envs/hunyuan3d/bin/python"
PIP="/opt/conda/envs/hunyuan3d/bin/pip"

echo "============================================="
echo "  Installing TripoSR on Hunyuan3D VM"
echo "============================================="

# Fix CUDA path for compilation (torchmcubes)
export PATH=/usr/local/cuda-12.4/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.4
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH

cd "$DIR" || exit 1
source /opt/conda/bin/activate hunyuan3d

# 1. Clone TripoSR repository if not already present
if [ ! -d "TripoSR" ]; then
    echo "[1/3] Cloning TripoSR..."
    git clone https://github.com/VAST-AI-Research/TripoSR.git
else
    echo "[1/3] TripoSR already cloned, pulling latest..."
    cd TripoSR && git pull && cd ..
fi

# 2. Install TripoSR dependencies
echo "[2/3] Installing TripoSR dependencies..."
cd TripoSR
$PIP install -r requirements.txt

# 3. Add TripoSR to Python path (symlink the tsr module)
echo "[3/3] Linking TripoSR module..."
cd "$DIR"
if [ ! -L "tsr" ] && [ ! -d "tsr" ]; then
    ln -s TripoSR/tsr tsr
    echo "  → Created symlink: tsr → TripoSR/tsr"
else
    echo "  → tsr module already accessible"
fi

echo "============================================="
echo "  TripoSR Installation Complete!"
echo "  Test: $PYTHON -c 'from tsr.system import TSR; print(\"OK\")'"
echo "============================================="

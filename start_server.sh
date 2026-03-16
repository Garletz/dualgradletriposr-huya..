#!/bin/bash
# =============================================================================
# Server Startup Script — TripoSR + Hunyuan3D-2.1
# Run on GCP VM (hunyuan3d-vm)
# =============================================================================
DIR="/home/Administrateur/Hunyuan3D-2.1"
PYTHON="/opt/conda/envs/hunyuan3d/bin/python"

cd "$DIR" || exit 1
source /opt/conda/bin/activate hunyuan3d

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================="
echo "  3D Generation Server — Starting Up"
echo "============================================="

# Kill any existing server processes
echo "Cleaning up old processes..."
pkill -f gradio_app.py
pkill -f api_server.py
sleep 2

# Create cache directories
mkdir -p save_dir

# Start the dual-model server
echo "Starting Gradio server (TripoSR + Hunyuan3D)..."
nohup $PYTHON gradio_app.py \
    --host 0.0.0.0 \
    --port 7860 \
    --low_vram_mode \
    > server.log 2>&1 &

echo "Server backgrounded (PID: $!)"
echo "Logs: tail -f $DIR/server.log"
echo "URL:  http://$(hostname -I | awk '{print $1}'):7860"
echo "============================================="

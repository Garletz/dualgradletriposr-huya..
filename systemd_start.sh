#!/bin/bash
# =============================================================================
# Systemd auto-start wrapper for the 3D Generation Server
# =============================================================================
source /opt/conda/bin/activate hunyuan3d
export PYTHONUNBUFFERED=1
cd /home/Administrateur/Hunyuan3D-2.1

echo "============================================================"
echo "  [SystemD] Starting Dual-Model 3D Generation Server..."
echo "============================================================"
exec python gradio_app.py

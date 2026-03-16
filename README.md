# 3D Generation Server

Dual-model image-to-3D generation server running on a GCP Virtual Machine.

## Models

| Model | Speed | Output | VRAM |
|---|---|---|---|
| **TripoSR** | 0.5s (A100) | Mesh with vertex colors | ~6GB |
| **Hunyuan3D-2.1** | 30-60s | PBR textured mesh | ~12-22GB |

## Architecture

```
gradio_app.py                      <- Single Gradio server (both models)
├── tsr -> TripoSR/tsr             <- TripoSR core module (symlinked)
├── hy3dshape -> Hunyuan...        <- Hunyuan3D shape module (symlinked)
├── hy3dpaint -> Hunyuan...        <- Hunyuan3D paint module (symlinked)
├── assets -> Hunyuan...           <- Shared examples (symlinked)
├── mesh_utils.py                  <- OBJ/GLB conversion helpers
├── TripoSR/                       <- TripoSR repository
└── Hunyuan3D-2.1-Repo/            <- Hunyuan3D repository
```

## GCP VM Deployment

### Setup Instructions
SSH into the Virtual Machine and run the required dependency installation scripts:
```bash
# SSH into the VM
gcloud compute ssh hunyuan3d-vm

# Install TripoSR (run once)
bash install_triposr.sh

# Start the server
bash start_server.sh
```

### Access Points
- **Gradio UI**: `http://<VM_EXTERNAL_IP>:7860`
- **REST API Endpoints**:
  - `POST /generate_triposr` - Trigger fast mesh generation from an image input
  - `POST /generate_hunyuan` - Trigger high-quality static mesh generation with optional PBR texture step

## Core System Files

| File | Purpose |
|---|---|
| `gradio_app.py` | Main server execution logic deployed to the VM |
| `install_triposr.sh` | TripoSR environment dependencies config on the VM |
| `start_server.sh` | Main server startup script handling environment variables |
| `mesh_utils.py` | Core mathematical OBJ to GLB mesh conversion logic |
| `Hunyuan3D-2.1-Repo/` | Full Hunyuan3D repository source for reference |

## REST API Examples

### TripoSR Pipeline
```bash
curl -X POST http://localhost:7860/generate_triposr \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_string>", "remove_background": true}'
```

### Hunyuan3D Pipeline
```bash
curl -X POST http://localhost:7860/generate_hunyuan \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_string>", "textured": true, "steps": 50}'
```

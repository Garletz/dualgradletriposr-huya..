# =============================================================================
# Dual-Model 3D Generation Server: TripoSR + Hunyuan3D-2.1
# =============================================================================
# Runs on GCP VM (hunyuan3d-vm) with CUDA GPU
# TripoSR: Fast (~0.5s) single-image → mesh (MIT license)
# Hunyuan3D: High-quality shape + PBR texture generation
# =============================================================================

import sys
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')

# Torchvision compatibility fix (Hunyuan3D requirement)
try:
    from torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    pass
except Exception as e:
    print(f"Warning: torchvision fix failed: {e}")

import os
import gc
import json
import random
import shutil
import time
import base64
import io
import uuid
import tempfile
from glob import glob
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from PIL import Image

# =============================================================================
# CONSTANTS & SECURITY
# =============================================================================
API_KEY = "REPLACE_WITH_YOUR_KEY_HERE"
security = HTTPBearer()

def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.credentials != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials

MAX_SEED = 10_000_000
ENV = "Local"

if ENV == 'Huggingface':
    import spaces, subprocess, shlex
    os.system("cd /home/user/app/hy3dgen/texgen/differentiable_renderer/ && bash compile_mesh_painter.sh")
    subprocess.run(shlex.split("pip install custom_rasterizer-0.1-cp310-cp310-linux_x86_64.whl"), check=True)
else:
    class spaces:
        class GPU:
            def __init__(self, duration=60): self.duration = duration
            def __call__(self, func): return func

# =============================================================================
# VRAM MANAGEMENT — Only one model on GPU at a time
# =============================================================================
_current_gpu_model = None  # Track which model currently owns the GPU

def move_pipeline_to_device(pipeline, device):
    """Move a pipeline and its sub-models to a specific hardware device."""
    global _current_gpu_model
    target = str(device)
    print(f"[VRAM] Moving {type(pipeline).__name__} → {target}")
    try:
        if hasattr(pipeline, 'to'):
            pipeline.to(device)
        if hasattr(pipeline, 'models') and isinstance(pipeline.models, dict):
            for k, v in pipeline.models.items():
                if hasattr(v, 'to'):
                    v.to(device)
        for attr_name in ['conditioner', 'model', 'vae', 'transformer', 'unet', 'text_encoder']:
            attr = getattr(pipeline, attr_name, None)
            if isinstance(attr, torch.nn.Module):
                attr.to(device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if 'cuda' in target:
            _current_gpu_model = pipeline
    except Exception as e:
        print(f"[VRAM] Warning during move: {e}")

def clear_gpu():
    """Ensure GPU is free before loading a new model."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# =============================================================================
# TRIPOSR MODEL MANAGEMENT
# =============================================================================
HAS_TRIPOSR = False
triposr_model = None

def init_triposr(device='cuda'):
    """Initialize TripoSR model. Must be called after arg parsing."""
    global HAS_TRIPOSR, triposr_model
    try:
        from tsr.system import TSR
        from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation
        print("[TripoSR] Loading model from stabilityai/TripoSR...")
        triposr_model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        triposr_model.renderer.set_chunk_size(8192)
        triposr_model.to(device)
        HAS_TRIPOSR = True
        print("[TripoSR] Model loaded successfully.")
    except Exception as e:
        print(f"[TripoSR] Failed to load: {e}")
        HAS_TRIPOSR = False

def triposr_preprocess(image, do_remove_bg=True, foreground_ratio=0.85):
    """Preprocess image for TripoSR (background removal + resize)."""
    from tsr.utils import remove_background, resize_foreground

    def fill_background(img):
        img = np.array(img).astype(np.float32) / 255.0
        img = img[:, :, :3] * img[:, :, 3:4] + (1 - img[:, :, 3:4]) * 0.5
        return Image.fromarray((img * 255.0).astype(np.uint8))

    if do_remove_bg:
        import rembg
        rembg_session = rembg.new_session()
        image = image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        if image.mode == "RGBA":
            image = fill_background(image)
    return image

def triposr_generate(image, mc_resolution=256):
    """Generate 3D mesh from image using TripoSR."""
    from tsr.utils import to_gradio_3d_orientation

    device = next(triposr_model.parameters()).device
    scene_codes = triposr_model(image, device=device)
    mesh = triposr_model.extract_mesh(scene_codes, True, resolution=mc_resolution)[0]
    mesh = to_gradio_3d_orientation(mesh)
    return mesh

# =============================================================================
# HUNYUAN3D MODEL MANAGEMENT
# =============================================================================
HAS_HUNYUAN = False
HAS_TEXTUREGEN = False

# These are set during init
i23d_worker = None
tex_pipeline = None
rmbg_worker = None
face_reduce_worker = None

def init_hunyuan(model_path, subfolder, device='cuda'):
    """Initialize Hunyuan3D models. Must be called after arg parsing."""
    global HAS_HUNYUAN, HAS_TEXTUREGEN
    global i23d_worker, tex_pipeline, rmbg_worker, face_reduce_worker

    try:
        from hy3dshape import FaceReducer, Hunyuan3DDiTFlowMatchingPipeline
        from hy3dshape.pipelines import export_to_trimesh
        from hy3dshape.rembg import BackgroundRemover

        print("[Hunyuan3D] Loading shape model...")
        rmbg_worker = BackgroundRemover()
        i23d_worker = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path, subfolder=subfolder, use_safetensors=False, device=device,
        )
        move_pipeline_to_device(i23d_worker, 'cpu')
        face_reduce_worker = FaceReducer()
        HAS_HUNYUAN = True
        print("[Hunyuan3D] Shape model loaded.")
    except Exception as e:
        print(f"[Hunyuan3D] Failed to load shape model: {e}")
        import traceback; traceback.print_exc()
        HAS_HUNYUAN = False

    try:
        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        print("[Hunyuan3D] Loading texture model...")
        conf = Hunyuan3DPaintConfig(max_num_view=8, resolution=768)
        conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
        tex_pipeline = Hunyuan3DPaintPipeline(conf)
        move_pipeline_to_device(tex_pipeline, 'cpu')
        HAS_TEXTUREGEN = True
        print("[Hunyuan3D] Texture model loaded.")
    except Exception as e:
        print(f"[Hunyuan3D] Failed to load texture model: {e}")
        import traceback; traceback.print_exc()
        HAS_TEXTUREGEN = False

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def get_example_img_list():
    return sorted(glob('./assets/example_images/**/*.png', recursive=True))

def gen_save_folder(max_size=200):
    os.makedirs(SAVE_DIR, exist_ok=True)
    dirs = [f for f in Path(SAVE_DIR).iterdir() if f.is_dir()]
    if len(dirs) >= max_size:
        oldest = min(dirs, key=lambda x: x.stat().st_ctime)
        shutil.rmtree(oldest)
    folder = os.path.join(SAVE_DIR, str(uuid.uuid4()))
    os.makedirs(folder, exist_ok=True)
    return folder

def export_mesh(mesh, save_folder, textured=False, fmt='glb'):
    name = f'textured_mesh.{fmt}' if textured else f'white_mesh.{fmt}'
    path = os.path.join(save_folder, name)
    if fmt in ['glb', 'obj']:
        mesh.export(path, include_normals=textured)
    else:
        mesh.export(path)
    return path

def randomize_seed_fn(seed, randomize_seed):
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed

def build_model_viewer_html(save_folder, height=650, width=500, textured=False):
    related_path = "./textured_mesh.glb" if textured else "./white_mesh.glb"
    template_name = './assets/modelviewer-textured-template.html' if textured else './assets/modelviewer-template.html'
    output_html_path = os.path.join(save_folder, 'textured_mesh.html' if textured else 'white_mesh.html')
    offset = 50 if textured else 10
    with open(os.path.join(CURRENT_DIR, template_name), 'r', encoding='utf-8') as f:
        template_html = f.read()
    with open(output_html_path, 'w', encoding='utf-8') as f:
        template_html = template_html.replace('#height#', f'{height - offset}')
        template_html = template_html.replace('#width#', f'{width}')
        template_html = template_html.replace('#src#', f'{related_path}/')
        f.write(template_html)
    rel_path = os.path.relpath(output_html_path, SAVE_DIR)
    iframe_tag = f'<iframe src="/static/{rel_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    return f"<div style='height: {height}; width: 100%;'>{iframe_tag}</div>"

# =============================================================================
# GRADIO GENERATION CALLBACKS
# =============================================================================

@spaces.GPU(duration=30)
def gen_triposr(api_key, image, do_remove_bg=True, foreground_ratio=0.85, mc_resolution=256, pr=gr.Progress()):
    """Generate 3D mesh using TripoSR (fast path)."""
    if api_key != API_KEY:
        raise gr.Error("Invalid API Key! Access Denied. You are not authorized to use the GPU.")
    if not HAS_TRIPOSR:
        raise gr.Error("TripoSR is not available on this server.")
    if image is None:
        raise gr.Error("Please upload an image first.")

    pr(0.1, desc="Preprocessing image...")
    processed = triposr_preprocess(image, do_remove_bg, foreground_ratio)

    pr(0.3, desc="Generating 3D (TripoSR)...")
    start = time.time()
    mesh = triposr_generate(processed, mc_resolution)
    elapsed = time.time() - start

    pr(0.8, desc="Exporting mesh...")
    save_folder = gen_save_folder()

    # Export GLB
    glb_path = os.path.join(save_folder, 'white_mesh.glb')
    mesh.export(glb_path)

    # Export OBJ
    obj_path = os.path.join(save_folder, 'white_mesh.obj')
    mesh.export(obj_path)

    model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=False)

    pr(1.0, desc=f"TripoSR done in {elapsed:.1f}s!")
    return model_viewer_html, gr.update(value=glb_path), {
        'model': 'TripoSR',
        'time': f'{elapsed:.2f}s',
        'resolution': mc_resolution,
        'vertices': len(mesh.vertices),
        'faces': len(mesh.faces),
    }

@spaces.GPU(duration=60)
def gen_hunyuan_shape(api_key, image=None, steps=30, guidance_scale=5.0, seed=1234,
                      octree_resolution=256, check_box_rembg=True, num_chunks=8000,
                      randomize_seed=False, pr=gr.Progress()):
    """Generate 3D shape only using Hunyuan3D (no texture)."""
    if api_key != API_KEY:
        raise gr.Error("Invalid API Key! Access Denied. You are not authorized to use the GPU.")
    if not HAS_HUNYUAN:
        raise gr.Error("Hunyuan3D is not available on this server.")
    if image is None:
        raise gr.Error("Please upload an image first.")

    from hy3dshape.pipelines import export_to_trimesh

    # Offload TripoSR if loaded
    if HAS_TRIPOSR and triposr_model is not None:
        try:
            triposr_model.to('cpu')
        except:
            pass
    clear_gpu()

    move_pipeline_to_device(i23d_worker, 'cuda')
    pr(0.1, desc="Preparing models...")

    seed = int(randomize_seed_fn(seed, randomize_seed))
    save_folder = gen_save_folder()

    if check_box_rembg or image.mode == "RGB":
        pr(0.2, desc="Removing background...")
        image = rmbg_worker(image.convert('RGB'))

    pr(0.3, desc="Generating 3D shape (Hunyuan-DiT)...")
    generator = torch.Generator().manual_seed(seed)
    outputs = i23d_worker(
        image=image,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        output_type='mesh'
    )

    pr(0.8, desc="Exporting mesh...")
    mesh = export_to_trimesh(outputs)[0]
    move_pipeline_to_device(i23d_worker, 'cpu')

    path = export_mesh(mesh, save_folder, textured=False)
    model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=False)

    pr(1.0, desc="Shape generation complete!")
    return (
        model_viewer_html,
        gr.update(value=path),
        {'model': 'Hunyuan3D-2.1', 'mode': 'shape_only', 'seed': seed,
         'faces': int(mesh.faces.shape[0]), 'vertices': int(mesh.vertices.shape[0])},
        seed,
    )

@spaces.GPU(duration=120)
def gen_hunyuan_textured(api_key, image=None, steps=50, guidance_scale=7.5, seed=1234,
                         octree_resolution=256, check_box_rembg=False, num_chunks=200000,
                         randomize_seed=False, pr=gr.Progress()):
    """Generate textured 3D model using Hunyuan3D (shape + paint)."""
    if api_key != API_KEY:
        raise gr.Error("Invalid API Key! Access Denied. You are not authorized to use the GPU.")
    if not HAS_HUNYUAN:
        raise gr.Error("Hunyuan3D is not available on this server.")
    if not HAS_TEXTUREGEN:
        raise gr.Error("Hunyuan3D texture pipeline is not available.")
    if image is None:
        raise gr.Error("Please upload an image first.")

    from hy3dshape.pipelines import export_to_trimesh

    # Offload TripoSR if loaded
    if HAS_TRIPOSR and triposr_model is not None:
        try:
            triposr_model.to('cpu')
        except:
            pass

    # Ensure texture pipeline starts on CPU
    move_pipeline_to_device(tex_pipeline, 'cpu')
    clear_gpu()

    move_pipeline_to_device(i23d_worker, 'cuda')
    pr(0.1, desc="Preparing models...")

    seed = int(randomize_seed_fn(seed, randomize_seed))
    save_folder = gen_save_folder()

    if check_box_rembg or image.mode == "RGB":
        pr(0.15, desc="Removing background...")
        image = rmbg_worker(image.convert('RGB'))

    pr(0.2, desc="Generating 3D shape (Hunyuan-DiT)...")
    generator = torch.Generator().manual_seed(seed)
    outputs = i23d_worker(
        image=image,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        output_type='mesh'
    )

    pr(0.5, desc="Exporting shape...")
    mesh = export_to_trimesh(outputs)[0]
    move_pipeline_to_device(i23d_worker, 'cpu')
    clear_gpu()

    pr(0.55, desc="Reducing face count...")
    mesh = face_reduce_worker(mesh)
    path = export_mesh(mesh, save_folder, textured=False, fmt='obj')

    pr(0.6, desc="Generating texture (Hunyuan-Paint)...")
    move_pipeline_to_device(tex_pipeline, 'cuda')
    text_path = os.path.join(save_folder, 'textured_mesh.obj')
    path_textured = tex_pipeline(mesh_path=path, image_path=image, output_mesh_path=text_path, save_glb=False)
    move_pipeline_to_device(tex_pipeline, 'cpu')

    pr(0.9, desc="Converting to GLB...")
    glb_path = os.path.join(save_folder, 'textured_mesh.glb')
    try:
        from hy3dpaint.DifferentiableRenderer.mesh_utils import convert_obj_to_glb
        convert_obj_to_glb(path_textured, glb_path)
    except Exception:
        import trimesh
        m = trimesh.load(path_textured)
        m.export(glb_path)

    model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=True)

    pr(1.0, desc="Textured generation complete!")
    return (
        model_viewer_html,
        gr.update(value=path),
        gr.update(value=glb_path),
        {'model': 'Hunyuan3D-2.1', 'mode': 'textured', 'seed': seed,
         'faces': int(mesh.faces.shape[0]), 'vertices': int(mesh.vertices.shape[0])},
        seed,
    )

# =============================================================================
# GRADIO UI
# =============================================================================
def build_app():
    title = '3D Generator — TripoSR + Hunyuan3D-2.1'

    dashboard_html = f"""
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); padding: 16px 20px; border-radius: 12px; margin-bottom: 20px; display: flex; align-items: center; gap: 16px; border: 1px solid #334155;">
        <div style="display: flex; gap: 8px; align-items: center;">
            <div style="width: 10px; height: 10px; background-color: #22c55e; border-radius: 50%; box-shadow: 0 0 8px #22c55e;"></div>
            <span style="color: #e2e8f0; font-weight: 600; font-size: 0.95em;">GPU Backend Active</span>
        </div>
        <span style="color: #64748b; font-size: 0.85em;">|</span>
        <span style="color: {'#22c55e' if HAS_TRIPOSR else '#ef4444'}; font-size: 0.85em;">
            TripoSR: {'✓ Ready' if HAS_TRIPOSR else '✗ Not loaded'}
        </span>
        <span style="color: #64748b; font-size: 0.85em;">|</span>
        <span style="color: {'#22c55e' if HAS_HUNYUAN else '#ef4444'}; font-size: 0.85em;">
            Hunyuan3D: {'✓ Ready' if HAS_HUNYUAN else '✗ Not loaded'}
        </span>
        <span style="color: #64748b; font-size: 0.85em;">|</span>
        <span style="color: {'#22c55e' if HAS_TEXTUREGEN else '#f59e0b'}; font-size: 0.85em;">
            Texture Paint: {'✓ Ready' if HAS_TEXTUREGEN else '✗ Disabled'}
        </span>
    </div>
    """

    placeholder_html = """<div style='height: 650px; background: #0f172a; border-radius: 12px; border: 1px solid #1e293b; display: flex; align-items: center; justify-content: center;'>
        <div style='text-align: center; color: #64748b;'>
            <p style="font-size: 2em; margin-bottom: 8px;">🎨</p>
            <p>Upload an image and click a generation button</p>
        </div>
    </div>"""

    with gr.Blocks(theme=gr.themes.Base(), title=title, analytics_enabled=False) as demo:
        gr.HTML(f"<div style='text-align: center; margin-bottom: 4px;'><h1 style='margin: 0; color: #e2e8f0;'>{title}</h1><p style='color: #64748b; margin: 4px 0 0 0;'>Fast preview with TripoSR · High-quality output with Hunyuan3D</p></div>")
        gr.HTML(dashboard_html)

        with gr.Row():
            # --- LEFT PANEL: Input & Controls ---
            with gr.Column(scale=3):
                api_key_input = gr.Textbox(label="🔑 API Key (Bearer Token)", type="password", placeholder="Enter the secret key to unlock generation")
                image = gr.Image(label='Input Image', type='pil', image_mode='RGBA', height=290)

                gr.Markdown("### ⚡ Quick Generation")
                with gr.Row():
                    btn_triposr = gr.Button(
                        value='⚡ Quick 3D (TripoSR)',
                        variant='secondary',
                        visible=HAS_TRIPOSR,
                        min_width=120
                    )

                gr.Markdown("### 🎨 High Quality Generation")
                with gr.Row():
                    btn_shape = gr.Button(
                        value='🔷 Shape Only (Hunyuan)',
                        variant='primary',
                        visible=HAS_HUNYUAN,
                        min_width=120
                    )
                    btn_textured = gr.Button(
                        value='🎨 Textured 3D (Hunyuan)',
                        variant='primary',
                        visible=HAS_TEXTUREGEN,
                        min_width=120
                    )

                # Hidden file outputs for downloads
                with gr.Group(visible=False):
                    file_out = gr.File(label="File")
                    file_out2 = gr.File(label="File")

                with gr.Accordion("⚙️ Options", open=False):
                    with gr.Tab("TripoSR"):
                        tripo_remove_bg = gr.Checkbox(value=True, label="Remove Background")
                        tripo_fg_ratio = gr.Slider(label="Foreground Ratio", minimum=0.5, maximum=1.0, value=0.85, step=0.05)
                        tripo_mc_res = gr.Slider(label="Marching Cubes Resolution", minimum=32, maximum=320, value=256, step=32)

                    with gr.Tab("Hunyuan3D"):
                        with gr.Row():
                            check_box_rembg = gr.Checkbox(value=True, label='Remove Background', min_width=100)
                            randomize_seed = gr.Checkbox(label="Randomize seed", value=True, min_width=100)
                        seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=1234)
                        num_steps = gr.Slider(maximum=100, minimum=1, value=30, step=1, label='Inference Steps')
                        octree_resolution = gr.Slider(maximum=512, minimum=16, value=256, label='Octree Resolution')

            # --- RIGHT PANEL: Output ---
            with gr.Column(scale=6):
                with gr.Tabs(selected='viewer_panel') as tabs_output:
                    with gr.Tab('3D Viewer', id='viewer_panel'):
                        html_viewer = gr.HTML(placeholder_html, label='Output')
                    with gr.Tab('Statistics', id='stats_panel'):
                        stats = gr.Json({}, label='Generation Stats')

                with gr.Row():
                    # Example gallery
                    example_is = get_example_img_list()
                    if example_is:
                        gr.Examples(examples=example_is, inputs=[image], label="Examples", examples_per_page=12)

        # --- EVENT WIRING ---
        btn_triposr.click(
            gen_triposr,
            inputs=[api_key_input, image, tripo_remove_bg, tripo_fg_ratio, tripo_mc_res],
            outputs=[html_viewer, file_out, stats]
        )

        btn_shape.click(
            gen_hunyuan_shape,
            inputs=[api_key_input, image, num_steps, gr.State(5.0), seed, octree_resolution, check_box_rembg, gr.State(8000), randomize_seed],
            outputs=[html_viewer, file_out, stats, seed]
        )

        btn_textured.click(
            gen_hunyuan_textured,
            inputs=[api_key_input, image, gr.State(50), gr.State(7.5), seed, octree_resolution, check_box_rembg, gr.State(200000), randomize_seed],
            outputs=[html_viewer, file_out, file_out2, stats, seed]
        )

    return demo

# =============================================================================
# FASTAPI REST ENDPOINTS
# =============================================================================
app = FastAPI()

class TripoSRRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded input image")
    remove_background: bool = True
    foreground_ratio: float = 0.85
    mc_resolution: int = 256

class HunyuanRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded input image")
    remove_background: bool = True
    seed: int = 1234
    steps: int = 30
    textured: bool = False

def _decode_base64_image(b64_string):
    img_data = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_data)).convert("RGBA")

@app.post("/generate_triposr")
async def api_generate_triposr(request: TripoSRRequest, api_key: str = Depends(verify_api_key)):
    try:
        image = _decode_base64_image(request.image)
        processed = triposr_preprocess(image, request.remove_background, request.foreground_ratio)
        mesh = triposr_generate(processed, request.mc_resolution)
        save_folder = gen_save_folder()
        glb_path = os.path.join(save_folder, 'mesh.glb')
        mesh.export(glb_path)
        with open(glb_path, 'rb') as f:
            glb_b64 = base64.b64encode(f.read()).decode('utf-8')
        return {"glb_base64": glb_b64, "vertices": len(mesh.vertices), "faces": len(mesh.faces)}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)}

@app.post("/generate_hunyuan")
async def api_generate_hunyuan(request: HunyuanRequest, api_key: str = Depends(verify_api_key)):
    try:
        image = _decode_base64_image(request.image)
        if request.textured:
            result = gen_hunyuan_textured(
                image=image, steps=request.steps, seed=request.seed,
                check_box_rembg=request.remove_background
            )
        else:
            result = gen_hunyuan_shape(
                image=image, steps=request.steps, seed=request.seed,
                check_box_rembg=request.remove_background
            )
        return {"status": "ok", "stats": result[-2] if isinstance(result[-2], dict) else {}}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)}

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Dual-Model 3D Generation Server")
    parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2.1')
    parser.add_argument("--subfolder", type=str, default='hunyuan3d-dit-v2-1')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--cache-path', type=str, default='./save_dir')
    parser.add_argument('--disable-triposr', action='store_true', help='Skip TripoSR loading')
    parser.add_argument('--disable-hunyuan', action='store_true', help='Skip Hunyuan3D loading')
    parser.add_argument('--low_vram_mode', action='store_true')
    args = parser.parse_args()

    SAVE_DIR = args.cache_path
    os.makedirs(SAVE_DIR, exist_ok=True)
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    HTML_HEIGHT = 650
    HTML_WIDTH = 500

    # --- MODEL INITIALIZATION ---
    print("=" * 60)
    print("  3D Generation Server — Initializing Models")
    print("=" * 60)

    if not args.disable_triposr:
        init_triposr(device=args.device)
        # Move TripoSR to CPU after init if Hunyuan is also loading
        if not args.disable_hunyuan and HAS_TRIPOSR:
            triposr_model.to('cpu')
            clear_gpu()

    if not args.disable_hunyuan:
        init_hunyuan(args.model_path, args.subfolder, device=args.device)

    if args.low_vram_mode:
        clear_gpu()
        print("[VRAM] Low VRAM mode: all models offloaded to CPU at startup.")

    print("=" * 60)
    print(f"  TripoSR:  {'✓ READY' if HAS_TRIPOSR else '✗ NOT AVAILABLE'}")
    print(f"  Hunyuan:  {'✓ READY' if HAS_HUNYUAN else '✗ NOT AVAILABLE'}")
    print(f"  Texture:  {'✓ READY' if HAS_TEXTUREGEN else '✗ NOT AVAILABLE'}")
    print(f"  Port:     {args.port}")
    print("=" * 60)

    # --- STATIC FILES & GRADIO MOUNT ---
    static_dir = Path(SAVE_DIR).absolute()
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")

    demo = build_app()
    app = gr.mount_gradio_app(app, demo, path="/")
    uvicorn.run(app, host=args.host, port=args.port)

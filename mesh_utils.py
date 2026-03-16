import os
import cv2
import numpy as np
from io import StringIO
from typing import Optional, Tuple, Dict, Any

# Try to import bpy, but don't fail if it's missing
try:
    import bpy
    HAS_BPY = True
except ImportError:
    HAS_BPY = False
    print("Warning: bpy (Blender) not found. Using trimesh/numpy fallbacks for some functions.")

import trimesh

def _safe_extract_attribute(obj: Any, attr_path: str, default: Any = None) -> Any:
    """Extract nested attribute safely from object."""
    try:
        for attr in attr_path.split("."):
            obj = getattr(obj, attr)
        return obj
    except AttributeError:
        return default

def _convert_to_numpy(data: Any, dtype: np.dtype) -> Optional[np.ndarray]:
    """Convert data to numpy array with specified dtype, handling None values."""
    if data is None:
        return None
    return np.asarray(data, dtype=dtype)

def load_mesh(mesh):
    """Load mesh data including vertices, faces, UV coordinates and texture."""
    # Use trimesh if it's a path or already a mesh object
    if isinstance(mesh, str):
        mesh = trimesh.load(mesh)
    
    if hasattr(mesh, "vertices"):
        vtx_pos = mesh.vertices
        pos_idx = mesh.faces
        vtx_uv = _safe_extract_attribute(mesh, "visual.uv")
        if vtx_uv is None:
             vtx_uv = np.zeros((vtx_pos.shape[0], 2), dtype=np.float32)
        uv_idx = pos_idx
    else:
        # Extract from generic object if it follows the attribute pattern
        vtx_pos = _safe_extract_attribute(mesh, "vertices")
        pos_idx = _safe_extract_attribute(mesh, "faces")
        vtx_uv = _safe_extract_attribute(mesh, "visual.uv")
        uv_idx = pos_idx

    # Convert to numpy arrays with appropriate dtypes
    vtx_pos = _convert_to_numpy(vtx_pos, np.float32)
    pos_idx = _convert_to_numpy(pos_idx, np.int32)
    vtx_uv = _convert_to_numpy(vtx_uv, np.float32)
    uv_idx = _convert_to_numpy(uv_idx, np.int32)

    texture_data = None
    return vtx_pos, pos_idx, vtx_uv, uv_idx, texture_data

def _get_base_path_and_name(mesh_path: str) -> Tuple[str, str]:
    """Get base path without extension and mesh name."""
    base_path = os.path.splitext(mesh_path)[0]
    name = os.path.basename(base_path)
    return base_path, name

def _save_texture_map(
    texture: np.ndarray,
    base_path: str,
    suffix: str = "",
    image_format: str = ".jpg",
    color_convert: Optional[int] = None,
) -> str:
    """Save texture map with optional color conversion."""
    path = f"{base_path}{suffix}{image_format}"
    processed_texture = (texture * 255).astype(np.uint8)

    if color_convert is not None:
        processed_texture = cv2.cvtColor(processed_texture, color_convert)
        cv2.imwrite(path, processed_texture)
    else:
        cv2.imwrite(path, processed_texture[..., ::-1])  # RGB to BGR

    return os.path.basename(path)

def _create_obj_content(
    vtx_pos: np.ndarray, vtx_uv: np.ndarray, pos_idx: np.ndarray, uv_idx: np.ndarray, name: str
) -> str:
    """Create OBJ file content."""
    buffer = StringIO()
    buffer.write(f"mtllib {name}.mtl\no {name}\n")
    np.savetxt(buffer, vtx_pos, fmt="v %.6f %.6f %.6f")
    np.savetxt(buffer, vtx_uv, fmt="vt %.6f %.6f")
    buffer.write("s 0\nusemtl Material\n")

    pos_idx_plus1 = pos_idx + 1
    uv_idx_plus1 = uv_idx + 1
    
    # Efficient face writing
    for i in range(len(pos_idx_plus1)):
        p = pos_idx_plus1[i]
        u = uv_idx_plus1[i]
        buffer.write(f"f {p[0]}/{u[0]} {p[1]}/{u[1]} {p[2]}/{u[2]}\n")

    return buffer.getvalue()

def save_obj_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=None, roughness=None, normal=None):
    """Save mesh as OBJ file with textures and material."""
    vtx_pos = _convert_to_numpy(vtx_pos, np.float32)
    vtx_uv = _convert_to_numpy(vtx_uv, np.float32)
    pos_idx = _convert_to_numpy(pos_idx, np.int32)
    uv_idx = _convert_to_numpy(uv_idx, np.int32)

    base_path, name = _get_base_path_and_name(mesh_path)
    obj_content = _create_obj_content(vtx_pos, vtx_uv, pos_idx, uv_idx, name)
    with open(mesh_path, "w") as obj_file:
        obj_file.write(obj_content)

    texture_maps = {}
    texture_maps["diffuse"] = _save_texture_map(texture, base_path)
    
    if metallic is not None:
        texture_maps["metallic"] = _save_texture_map(metallic, base_path, "_metallic", color_convert=cv2.COLOR_RGB2GRAY)
    if roughness is not None:
        texture_maps["roughness"] = _save_texture_map(roughness, base_path, "_roughness", color_convert=cv2.COLOR_RGB2GRAY)
    if normal is not None:
        texture_maps["normal"] = _save_texture_map(normal, base_path, "_normal")

    _create_mtl_file(base_path, texture_maps, metallic is not None)

def _create_mtl_file(base_path: str, texture_maps: Dict[str, str], is_pbr: bool):
    """Create MTL material file."""
    mtl_path = f"{base_path}.mtl"
    with open(mtl_path, "w") as f:
        f.write("newmtl Material\n")
        f.write("Kd 0.800 0.800 0.800\n")
        f.write("illum 2\n")
        f.write(f"map_Kd {texture_maps['diffuse']}\n")
        if is_pbr:
            if "metallic" in texture_maps: f.write(f"map_Pm {texture_maps['metallic']}\n")
            if "roughness" in texture_maps: f.write(f"map_Pr {texture_maps['roughness']}\n")
            if "normal" in texture_maps: f.write(f"map_Bump {texture_maps['normal']}\n")

def save_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=None, roughness=None, normal=None):
    """Save mesh using OBJ format."""
    save_obj_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=metallic, roughness=roughness, normal=normal)

def convert_obj_to_glb(obj_path: str, glb_path: str, shade_type: str = "SMOOTH", auto_smooth_angle: float = 60, merge_vertices: bool = False) -> bool:
    """Convert OBJ to GLB using bpy if available, otherwise fallback to trimesh."""
    if HAS_BPY:
        try:
            # Blender implementation
            import math
            if "convert" not in bpy.data.scenes: bpy.data.scenes.new("convert")
            bpy.context.window.scene = bpy.data.scenes["convert"]
            for obj in bpy.context.scene.objects: bpy.data.objects.remove(obj, do_unlink=True)
            bpy.ops.wm.obj_import(filepath=obj_path)
            bpy.ops.export_scene.gltf(filepath=glb_path, use_active_scene=True)
            return True
        except Exception:
            pass
    
    # Trimesh fallback
    try:
        m = trimesh.load(obj_path)
        m.export(glb_path)
        return True
    except Exception:
        return False
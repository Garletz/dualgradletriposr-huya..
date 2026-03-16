# Shape3D VM — Integration Guide for DataVerse

> **Purpose**: This document explains how the DataVerse application should consume the Shape3D API hosted on `your-shape3d-vm-endpoint.com` to generate 3D objects from 2D images and render them inside the spherical universe.

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  DataVerse (Frontend — Three.js)                                │
│                                                                 │
│  1. Agent generates/selects a 2D reference image (Imagen 3.0)   │
│  2. Preprocessing: isolate object, white BG, centered framing   │
│  3. POST base64 image → Shape3D API                             │
│  4. Wait for GLB binary response                                │
│  5. Load into Three.js scene (Mesh or PointCloud)               │
└────────────────────────┬────────────────────────────────────────┘
                         │  HTTPS (Cloudflare)
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Shape3D VM  (GCP — your-shape3d-vm-endpoint.com)                   │
│                                                                 │
│  TripoSR   → Fast (~3-8s), white mesh, MIT license              │
│  Hunyuan3D → Slower (~30-90s), high-quality shape, no texture   │
│                                                                 │
│  Auth: Bearer Token (HTTP Header)                               │
│  Output: GLB binary file                                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. API Reference

### Authentication
Every request **must** include the API key as a Bearer token:
```
Authorization: Bearer <API_KEY>
```
The key is stored in the DataVerse environment (`.env` or secret manager). **Never hardcode it in frontend bundles.**

### Endpoints

| Endpoint | Model | Speed | Best For |
|---|---|---|---|
| `POST /generate_triposr` | TripoSR | ~3-8s | Fast previews, simple shapes, real-time workflows |
| `POST /generate_hunyuan` | Hunyuan3D | ~30-90s | Complex organic shapes, final-quality assets |

### Request Body (JSON)

**TripoSR:**
```json
{
  "image": "<base64_png>",
  "remove_background": true,
  "foreground_ratio": 0.85,
  "mc_resolution": 256
}
```

**Hunyuan3D (shape only, no texture):**
```json
{
  "image": "<base64_png>",
  "remove_background": true,
  "seed": 1234,
  "steps": 30,
  "textured": false
}
```

> [!IMPORTANT]
> **Always set `textured: false` for Hunyuan.** Textured generation takes 2-3 minutes and produces massive files. For DataVerse's sphere rendering, untextured white meshes are ideal — they're lightweight and can be styled with shaders and procedural materials on the client.

### Response
```json
{
  "glb_base64": "<base64_encoded_glb_file>",
  "vertices": 12450,
  "faces": 24900
}
```

> [!WARNING]
> The response can be **large** (5-30 MB base64 for high-res meshes). The calling service must handle this gracefully — see §5 for optimization strategies.

---

## 3. Image Preprocessing Pipeline (CRITICAL)

The quality of the 3D output is **90% determined by the input image**. Bad input = garbage mesh. Follow this pipeline strictly.

### What Makes a Good Input

| ✅ Good Input | ❌ Bad Input |
|---|---|
| Single object, centered | Multiple objects, cluttered scene |
| Clean white/transparent background | Complex background (room, landscape) |
| Full object visible, not cropped | Partially visible, cut off at edges |
| ~70-85% of frame filled by object | Tiny object lost in vast empty space |
| Slight 3/4 angle (shows depth) | Perfect frontal flat view (no depth cues) |
| Solid, well-defined shape | Thin/flat objects (paper, cards, screens) |

### Preprocessing Steps in DataVerse

```
Imagen 3.0 (or user upload)
    │
    ▼
┌──────────────────────────────────────────┐
│  Step 1: OBJECT ISOLATION                │
│  If the source image contains a scene,   │
│  use the agent to crop/isolate a single  │
│  object of interest. One object per      │
│  generation request.                     │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│  Step 2: BACKGROUND REMOVAL             │
│  Remove background → pure white (#FFF)  │
│  or transparent (RGBA with alpha = 0).   │
│  Options:                                │
│    • Client-side: use a WASM rembg lib   │
│    • Let the API do it (remove_bg=true)  │
│    • Best: do it client-side to save     │
│      bandwidth (don't send useless BG    │
│      pixels to the GPU server)           │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│  Step 3: FRAMING & CENTERING            │
│  Resize canvas to 512×512 or 768×768.   │
│  Center the object so it fills ~80% of  │
│  the frame. Add white padding around.   │
│  This is what the models expect.        │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│  Step 4: ENCODE TO BASE64 PNG           │
│  canvas.toDataURL("image/png")          │
│  Strip the "data:image/png;base64,"     │
│  prefix before sending to the API.      │
└──────────────────────────────────────────┘
```

> [!TIP]
> **Do preprocessing on the client (in the browser).** Use an offscreen `<canvas>` element. This avoids sending a 2MB scenic image over the network only for the server to throw away 80% of the pixels during background removal.

---

## 4. Calling the API from DataVerse (TypeScript)

### Service Example

```typescript
// shape3dService.ts
const SHAPE3D_API = process.env.NEXT_PUBLIC_SHAPE3D_URL; // "https://your-shape3d-vm-endpoint.com"
const SHAPE3D_KEY = process.env.SHAPE3D_API_KEY;          // Server-side only!

interface Shape3DResult {
  glb_base64: string;
  vertices: number;
  faces: number;
}

export async function generateShape(
  imageBase64: string,
  model: "triposr" | "hunyuan" = "triposr"
): Promise<Shape3DResult> {
  const endpoint = model === "triposr"
    ? `${SHAPE3D_API}/generate_triposr`
    : `${SHAPE3D_API}/generate_hunyuan`;

  const body = model === "triposr"
    ? { image: imageBase64, remove_background: true, mc_resolution: 256 }
    : { image: imageBase64, remove_background: true, steps: 30, textured: false };

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120_000); // 2min timeout

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${SHAPE3D_KEY}`,
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });

    clearTimeout(timeout);

    if (!res.ok) throw new Error(`Shape3D error: ${res.status}`);
    const data: Shape3DResult = await res.json();
    if ("error" in data) throw new Error((data as any).error);
    return data;
  } catch (err) {
    clearTimeout(timeout);
    throw err;
  }
}
```

> [!CAUTION]
> **Never call the Shape3D API directly from the browser.** The API key would be exposed in DevTools → Network tab. Always proxy through your own backend (Next.js API route, Supabase Edge Function, etc.). The browser calls your backend, your backend calls Shape3D.

### Choosing the Right Model

```
Is this a quick preview or real-time interaction?
  → YES → TripoSR (fast, ~5s)
  
Is this a final, permanent asset the user will keep?
  → YES → Hunyuan3D (quality, ~40s)

Is the shape simple (sphere, cube, basic object)?
  → YES → TripoSR is more than enough

Is the shape organic/complex (animal, character, detailed prop)?
  → YES → Hunyuan3D will capture more detail
```

---

## 5. Loading GLB into Three.js

### Converting Base64 → Three.js Object

```typescript
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader";
import * as THREE from "three";

function base64ToArrayBuffer(base64: string): ArrayBuffer {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

async function loadGLBFromBase64(glbBase64: string): Promise<THREE.Group> {
  const buffer = base64ToArrayBuffer(glbBase64);
  const loader = new GLTFLoader();

  return new Promise((resolve, reject) => {
    loader.parse(buffer, "", (gltf) => {
      resolve(gltf.scene);
    }, reject);
  });
}
```

### Option A: Direct Mesh Placement (< 50k faces)

Use when the mesh is small enough to not impact frame rate:

```typescript
async function placeOnSphere(glbBase64: string, position: THREE.Vector3, scale: number) {
  const model = await loadGLBFromBase64(glbBase64);

  // Normalize scale (models come in arbitrary sizes)
  const box = new THREE.Box3().setFromObject(model);
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z);
  const normalizedScale = scale / maxDim;
  model.scale.setScalar(normalizedScale);

  // Position on sphere surface
  model.position.copy(position);
  model.lookAt(0, 0, 0); // Orient outward from sphere center

  scene.add(model);
}
```

### Option B: Point Cloud Conversion (> 50k faces — RECOMMENDED)

For performance-critical scenes with many objects, convert the mesh vertices into a lightweight `THREE.Points` object:

```typescript
function meshToPointCloud(
  model: THREE.Group,
  maxPoints: number = 8000,
  pointSize: number = 0.02,
  color: THREE.Color = new THREE.Color(0x00ffcc)
): THREE.Points {
  // Extract all vertices from the model
  const allVertices: number[] = [];
  model.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const positions = child.geometry.attributes.position;
      for (let i = 0; i < positions.count; i++) {
        allVertices.push(positions.getX(i), positions.getY(i), positions.getZ(i));
      }
    }
  });

  // Downsample if too many vertices
  const totalVertices = allVertices.length / 3;
  const stride = Math.max(1, Math.floor(totalVertices / maxPoints));
  const sampledPositions: number[] = [];

  for (let i = 0; i < totalVertices; i += stride) {
    sampledPositions.push(
      allVertices[i * 3],
      allVertices[i * 3 + 1],
      allVertices[i * 3 + 2]
    );
  }

  // Create Points geometry
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(sampledPositions, 3));

  const material = new THREE.PointsMaterial({
    size: pointSize,
    color,
    transparent: true,
    opacity: 0.85,
    sizeAttenuation: true,
  });

  return new THREE.Points(geometry, material);
}
```

### Decision Logic: Mesh vs Point Cloud

```typescript
async function add3DObject(glbBase64: string, result: Shape3DResult, position: THREE.Vector3) {
  const model = await loadGLBFromBase64(glbBase64);
  const objectsOnSphere = scene.children.length; // rough count

  // Decision matrix
  const useMesh = result.faces < 30_000 && objectsOnSphere < 20;

  if (useMesh) {
    // Direct mesh: better quality, heavier
    placeOnSphere(glbBase64, position, 0.5);
  } else {
    // Point cloud: lightweight, sci-fi aesthetic, scales to 100+ objects
    const cloud = meshToPointCloud(model, 5000, 0.015);
    cloud.position.copy(position);
    cloud.lookAt(0, 0, 0);
    scene.add(cloud);
  }
}
```

> [!TIP]
> **Point clouds are not a downgrade — they're a design choice.** In DataVerse's cosmic/data-universe aesthetic, objects rendered as glowing point constellations look more cohesive and "native" to the sphere environment than solid meshes floating in space. They also allow you to animate individual points with vertex shaders for breathing/pulsing effects.

---

## 6. Performance Budget & Limits

| Metric | Safe Limit | Danger Zone |
|---|---|---|
| Solid meshes on sphere | 1-15 objects | > 20 → frame drops |
| Point cloud objects | 1-80 objects | > 100 → reduce points per cloud |
| Points per cloud | 3,000 - 8,000 | > 15,000 → GPU strain |
| Total scene triangles | < 500k | > 1M → janky on mobile |
| Concurrent API calls | 1 (sequential) | > 1 → VM has only 1 GPU |

> [!WARNING]
> **The VM has a single GPU.** Never fire multiple generation requests in parallel. Queue them and process one at a time. If a second request arrives while the first is generating, the server will block until the GPU is free, adding latency for both.

---

## 7. Full Agent Pipeline (Recommended Flow)

```
1. Agent receives user prompt ("create a crystal tree")
   │
2. Agent generates a 2D concept image via Imagen 3.0
   │  → Prompt engineering: "a crystal tree, white background,
   │    centered, 3/4 view, product photography style, no shadows"
   │
3. DataVerse preprocesses the image (client-side canvas):
   │  → Remove background (if not already white)
   │  → Center & pad to 512×512
   │  → Encode to base64 PNG
   │
4. DataVerse backend proxies the request to Shape3D API:
   │  → Model selection: TripoSR for preview, Hunyuan for final
   │  → Show loading spinner to user ("Generating 3D shape...")
   │
5. Shape3D VM processes image → returns GLB base64
   │
6. DataVerse receives the GLB response:
   │  → Decode base64 → ArrayBuffer → GLTFLoader.parse()
   │  → Check face count from response metadata
   │
7. Rendering decision:
   │  → < 30k faces + < 20 objects already on sphere → Mesh
   │  → Otherwise → Convert to PointCloud (5k-8k points)
   │
8. Place on sphere at the agent-determined position
   │  → Scale normalize
   │  → Orient outward (lookAt origin)
   │  → Optional: add glow/animation shader
   │
9. Agent confirms placement to user
```

---

## 8. Error Handling Checklist

| Error | Cause | Recovery |
|---|---|---|
| `401 Unauthorized` | Bad/missing API key | Check `.env`, never expose key client-side |
| `timeout` (>120s) | VM under heavy load or model crashed | Retry once, then notify user |
| `500 Internal Error` | Python crash on VM | Check VM logs (`sudo journalctl -u hunyuan3d`), restart service |
| Empty/corrupt GLB | Bad input image (too dark, no object) | Validate image before sending: check dimensions, non-blank pixels |
| `521 Cloudflare` | VM is off or service crashed | Check if VM is running in GCP console |
| Response too large | High-poly mesh (>500k faces) | Use `mc_resolution: 128` for TripoSR or reduce Hunyuan `steps` |

---

## Quick Reference Card

```
API URL:     https://your-shape3d-vm-endpoint.com
Auth:        Bearer <token from .env>
Fast model:  POST /generate_triposr  (~5s,  simple shapes)
HQ model:    POST /generate_hunyuan  (~40s, complex shapes, textured=false)
Input:       512×512 PNG, white BG, single centered object, base64
Output:      { glb_base64, vertices, faces }
Rendering:   GLTFLoader.parse() → Mesh or PointCloud based on face count
Max concur:  1 request at a time (single GPU)
```

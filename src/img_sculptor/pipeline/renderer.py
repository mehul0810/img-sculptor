"""Multi-angle PBR preview renderer (Blender-optional Cycles/Metal + texture-sampled perspective fallback)."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
import trimesh

from img_sculptor.core.metal_backend import metalfx_upscale


def _render_mesh_view(
    mesh: trimesh.Trimesh,
    base_rgb: Tuple[float, float, float],
    yaw_deg: float,
    resolution: Tuple[int, int] = (384, 512),
    albedo_img: Optional[Image.Image] = None,
) -> Image.Image:
    """Perspective Z-buffer + UV texture-sampled Blinn-Phong + SSS wrap + rim-light renderer."""
    w, h = resolution
    verts = mesh.vertices.copy()
    faces = mesh.faces
    normals = mesh.face_normals.copy()

    uvs = None
    tex_arr = None
    if albedo_img is not None and hasattr(mesh.visual, "uv") and mesh.visual.uv is not None and len(mesh.visual.uv) == len(verts):
        uvs = mesh.visual.uv
        tex_arr = np.asarray(albedo_img.convert("RGB"), dtype=np.float32)

    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    v_rot = verts @ rot_y.T
    n_rot = normals @ rot_y.T

    mins = v_rot.min(axis=0)
    maxs = v_rot.max(axis=0)
    span_y = max(1e-4, maxs[1] - mins[1])
    cx = (mins[0] + maxs[0]) * 0.5
    cy = (mins[1] + maxs[1]) * 0.5

    # Mild perspective camera at cam_dist along +Z
    cam_dist = span_y * 2.4
    focal = h * 0.84 * (cam_dist / span_y)
    dz = np.maximum(0.25, cam_dist - v_rot[:, 2])
    px = (v_rot[:, 0] - cx) * (focal / dz) + w * 0.5
    py = h * 0.5 - (v_rot[:, 1] - cy) * (focal / dz)
    pz = v_rot[:, 2]

    key_dir = np.array([0.45, 0.55, 0.70])
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.60, 0.25, 0.50])
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([0.0, 0.45, -0.89])
    rim_dir /= np.linalg.norm(rim_dir)
    view_dir = np.array([0.0, 0.0, 1.0])

    bg_y = np.linspace(22, 40, h, dtype=np.float32)[:, None, None]
    img_buf = np.broadcast_to(bg_y, (h, w, 3)).copy()
    z_buf = np.full((h, w), -1e9, dtype=np.float32)

    front_mask = n_rot[:, 2] > -0.10
    front_faces = faces[front_mask]
    front_normals = n_rot[front_mask]
    base_col = np.array(base_rgb, dtype=np.float32)

    for tri, fn in zip(front_faces, front_normals):
        x0, y0, z0 = px[tri[0]], py[tri[0]], pz[tri[0]]
        x1, y1, z1 = px[tri[1]], py[tri[1]], pz[tri[1]]
        x2, y2, z2 = px[tri[2]], py[tri[2]], pz[tri[2]]

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :]
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None]

        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = z_buf[min_y:max_y + 1, min_x:max_x + 1]
        update = inside & (z_interp > sub_z)
        if not np.any(update):
            continue

        if tex_arr is not None and uvs is not None:
            uv0, uv1, uv2 = uvs[tri[0]], uvs[tri[1]], uvs[tri[2]]
            u = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0]
            v = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1]
            th, tw, _ = tex_arr.shape
            tx = np.clip((u % 1.0) * (tw - 1), 0, tw - 1).astype(np.int32)
            ty = np.clip((1.0 - (v % 1.0)) * (th - 1), 0, th - 1).astype(np.int32)
            albedo = tex_arr[ty, tx]
        else:
            albedo = base_col

        diff_key = max(0.0, float(np.dot(fn, key_dir)))
        diff_fill = max(0.0, float(np.dot(fn, fill_dir))) * 0.35
        half_vec = key_dir + view_dir
        half_vec /= np.linalg.norm(half_vec)
        spec = (max(0.0, float(np.dot(fn, half_vec))) ** 24.0) * 0.22
        rim = ((1.0 - max(0.0, float(np.dot(fn, view_dir)))) ** 2.5) * max(0.0, float(np.dot(fn, rim_dir))) * 0.35
        sss_wrap = max(0.0, (float(np.dot(fn, key_dir)) + 0.35) / 1.35) * 0.18

        shaded = albedo * (0.16 + 0.78 * diff_key + diff_fill) + np.array([255, 220, 200], dtype=np.float32) * (spec + rim + sss_wrap * 0.35)
        shaded = np.clip(shaded, 0.0, 255.0)

        sub_z[update] = z_interp[update]
        sub_img = img_buf[min_y:max_y + 1, min_x:max_x + 1]
        sub_img[update] = shaded[update] if tex_arr is not None else shaded

    return Image.fromarray(img_buf.astype(np.uint8))


def render_silhouette_mask(
    mesh: trimesh.Trimesh,
    yaw_deg: float,
    resolution: Tuple[int, int] = (256, 320),
) -> np.ndarray:
    """Render an untextured binary silhouette mask (bool HxW) for reference IoU comparison."""
    w, h = resolution
    verts = mesh.vertices.copy()
    faces = mesh.faces
    normals = mesh.face_normals.copy()

    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    v_rot = verts @ rot_y.T
    n_rot = normals @ rot_y.T

    mins = v_rot.min(axis=0)
    maxs = v_rot.max(axis=0)
    span_y = max(1e-4, maxs[1] - mins[1])
    cx = (mins[0] + maxs[0]) * 0.5
    cy = (mins[1] + maxs[1]) * 0.5

    cam_dist = span_y * 2.4
    focal = h * 0.84 * (cam_dist / span_y)
    dz = np.maximum(0.25, cam_dist - v_rot[:, 2])
    px = (v_rot[:, 0] - cx) * (focal / dz) + w * 0.5
    py = h * 0.5 - (v_rot[:, 1] - cy) * (focal / dz)

    mask = np.zeros((h, w), dtype=bool)
    front_faces = faces[n_rot[:, 2] > -0.10]
    for tri in front_faces:
        x0, y0 = px[tri[0]], py[tri[0]]
        x1, y1 = px[tri[1]], py[tri[1]]
        x2, y2 = px[tri[2]], py[tri[2]]
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        xs = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :]
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        mask[min_y:max_y + 1, min_x:max_x + 1] |= inside
    return mask


def _try_blender_render(
    blender_path: str,
    glb_path: Path,
    renders_dir: Path,
    resolution: Tuple[int, int],
) -> Optional[Dict[str, str]]:
    """Optional headless Blender EEVEE/Cycles renderer; returns None cleanly on any failure."""
    script_path = renders_dir / "_blender_render.py"
    w, h = resolution
    script = f"""
import math, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_path)!r})
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'CYCLES'
scene.render.resolution_x = {w}
scene.render.resolution_y = {h}
bpy.ops.object.light_add(type='AREA', location=(2.2, 2.5, 2.5))
bpy.context.active_object.data.energy = 280
bpy.ops.object.light_add(type='AREA', location=(-2.0, 1.5, -2.0))
bpy.context.active_object.data.energy = 140
bpy.ops.object.camera_add()
cam = bpy.context.active_object
scene.camera = cam
views = {{'front': 0.0, 'three_quarter': 35.0, 'side_profile': 90.0, 'back': 180.0}}
for name, yaw in views.items():
    r = math.radians(yaw)
    dist = 3.0
    cam.location = (math.sin(r)*dist, 0.95, math.cos(r)*dist)
    cam.rotation_euler = (math.radians(88), 0.0, r)
    scene.render.filepath = str({str(renders_dir)!r} + '/' + name + '.png')
    bpy.ops.render.render(write_still=True)
"""
    try:
        script_path.write_text(script, encoding="utf-8")
        subprocess.run(
            [blender_path, "--background", "--python", str(script_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        script_path.unlink(missing_ok=True)
        out = {k: str(renders_dir / f"{k}.png") for k in ("front", "three_quarter", "side_profile", "back")}
        if all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in out.values()):
            return out
    except Exception:
        script_path.unlink(missing_ok=True)
    return None


def render_multiview_previews(
    skin_mesh: trimesh.Trimesh,
    base_rgb: Tuple[float, float, float],
    output_dir: Path,
    resolution: Tuple[int, int] = (384, 512),
    use_metalfx: bool = False,
    albedo_img: Optional[Image.Image] = None,
    blender_path: Optional[str] = None,
    render_backend: str = "auto",
    glb_path: Optional[Path] = None,
) -> Tuple[Dict[str, str], bool, str]:
    """Render front, 3/4, side profile, and back PNGs. Works fully with or without Blender."""
    renders_dir = output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    # Optional Blender path (only when explicitly requested or auto + available)
    if render_backend == "blender" and blender_path and glb_path and glb_path.exists():
        b_out = _try_blender_render(blender_path, glb_path, renders_dir, resolution)
        if b_out is not None:
            return b_out, False, "blender_headless"

    views = {
        "front": 0.0,
        "three_quarter": 35.0,
        "side_profile": 90.0,
        "back": 180.0,
    }
    paths: Dict[str, str] = {}
    metalfx_used = False
    w, h = resolution

    for name, yaw in views.items():
        out_path = renders_dir / f"{name}.png"
        if use_metalfx:
            base_res = (max(192, w // 2), max(256, h // 2))
            base_img = _render_mesh_view(skin_mesh, base_rgb, yaw_deg=yaw, resolution=base_res, albedo_img=albedo_img)
            tmp_path = renders_dir / f"{name}_base.png"
            base_img.save(tmp_path)
            if metalfx_upscale(tmp_path, out_path, w, h):
                tmp_path.unlink(missing_ok=True)
                metalfx_used = True
                paths[name] = str(out_path)
                continue
            tmp_path.unlink(missing_ok=True)

        img = _render_mesh_view(skin_mesh, base_rgb, yaw_deg=yaw, resolution=resolution, albedo_img=albedo_img)
        img.save(out_path)
        paths[name] = str(out_path)

    backend_used = "software_pbr+metalfx" if metalfx_used else "software_pbr"
    return paths, metalfx_used, backend_used

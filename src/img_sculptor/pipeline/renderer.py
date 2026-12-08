"""Multi-angle preview renderer (deterministic software PBR Z-buffer + optional Blender)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
import trimesh

from img_sculptor.core.metal_backend import metalfx_upscale


def _render_mesh_view(
    mesh: trimesh.Trimesh,
    base_rgb: Tuple[float, float, float],
    yaw_deg: float,
    resolution: Tuple[int, int] = (384, 512),
) -> Image.Image:
    """Fast vectorized orthographic Z-buffer + Blinn-Phong + rim-light renderer."""
    w, h = resolution
    verts = mesh.vertices.copy()
    faces = mesh.faces
    normals = mesh.face_normals.copy()

    # Rotate around Y axis by yaw_deg
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    v_rot = verts @ rot_y.T
    n_rot = normals @ rot_y.T

    # Fit bounding box into viewport with 10% margin
    mins = v_rot.min(axis=0)
    maxs = v_rot.max(axis=0)
    span_y = max(1e-4, maxs[1] - mins[1])
    scale = (h * 0.84) / span_y
    cx = (mins[0] + maxs[0]) * 0.5
    cy = (mins[1] + maxs[1]) * 0.5

    px = (v_rot[:, 0] - cx) * scale + w * 0.5
    py = h * 0.5 - (v_rot[:, 1] - cy) * scale
    pz = v_rot[:, 2]

    # Studio 3-point lighting
    key_dir = np.array([0.45, 0.55, 0.70])
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.60, 0.25, 0.50])
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([0.0, 0.45, -0.89])
    rim_dir /= np.linalg.norm(rim_dir)
    view_dir = np.array([0.0, 0.0, 1.0])

    # Background gradient
    bg_y = np.linspace(24, 42, h, dtype=np.float32)[:, None, None]
    img_buf = np.broadcast_to(bg_y, (h, w, 3)).copy()
    z_buf = np.full((h, w), -1e9, dtype=np.float32)

    # Backface culling in view space (+Z toward camera)
    front_mask = n_rot[:, 2] > -0.05
    front_faces = faces[front_mask]
    front_normals = n_rot[front_mask]

    # Rasterize triangles via bounding-box barycentric test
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

        # Shading
        diff_key = max(0.0, float(np.dot(fn, key_dir)))
        diff_fill = max(0.0, float(np.dot(fn, fill_dir))) * 0.35
        half_vec = key_dir + view_dir
        half_vec /= np.linalg.norm(half_vec)
        spec = (max(0.0, float(np.dot(fn, half_vec))) ** 24.0) * 0.22
        rim = ((1.0 - max(0.0, float(np.dot(fn, view_dir)))) ** 2.5) * max(0.0, float(np.dot(fn, rim_dir))) * 0.35
        # Subsurface wrap lighting approximation
        sss_wrap = max(0.0, (float(np.dot(fn, key_dir)) + 0.35) / 1.35) * 0.18

        shaded = base_col * (0.16 + 0.78 * diff_key + diff_fill) + np.array([255, 220, 200], dtype=np.float32) * (spec + rim + sss_wrap * 0.35)
        shaded = np.clip(shaded, 0.0, 255.0)

        sub_z[update] = z_interp[update]
        sub_img = img_buf[min_y:max_y + 1, min_x:max_x + 1]
        sub_img[update] = shaded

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
    scale = (h * 0.84) / span_y
    cx = (mins[0] + maxs[0]) * 0.5
    cy = (mins[1] + maxs[1]) * 0.5

    px = (v_rot[:, 0] - cx) * scale + w * 0.5
    py = h * 0.5 - (v_rot[:, 1] - cy) * scale

    mask = np.zeros((h, w), dtype=bool)
    front_faces = faces[n_rot[:, 2] > -0.05]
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


def render_multiview_previews(
    skin_mesh: trimesh.Trimesh,
    base_rgb: Tuple[float, float, float],
    output_dir: Path,
    resolution: Tuple[int, int] = (384, 512),
    use_metalfx: bool = False,
) -> Tuple[Dict[str, str], bool]:
    """Render front, 3/4, side profile, and back preview PNGs, optionally upscaled via MetalFX."""
    renders_dir = output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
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
            base_img = _render_mesh_view(skin_mesh, base_rgb, yaw_deg=yaw, resolution=base_res)
            tmp_path = renders_dir / f"{name}_base.png"
            base_img.save(tmp_path)
            if metalfx_upscale(tmp_path, out_path, w, h):
                tmp_path.unlink(missing_ok=True)
                metalfx_used = True
                paths[name] = str(out_path)
                continue
            tmp_path.unlink(missing_ok=True)

        img = _render_mesh_view(skin_mesh, base_rgb, yaw_deg=yaw, resolution=resolution)
        img.save(out_path)
        paths[name] = str(out_path)

    return paths, metalfx_used

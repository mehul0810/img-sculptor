"""Multi-angle local preview renderer with an optional explicit Blender backend."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
from PIL import Image
import trimesh


def _render_mesh_view(
    mesh: trimesh.Trimesh,
    base_rgb: Tuple[float, float, float],
    yaw_deg: float,
    resolution: Tuple[int, int] = (384, 512),
    albedo_img: Optional[Image.Image] = None,
    eyes_mesh: Optional[trimesh.Trimesh] = None,
    portrait: bool = False,
    *,
    face_mesh: Optional[trimesh.Trimesh] = None,
    lighting: str = "studio",
    closeup: bool | Literal["mouth"] = False,
) -> Image.Image:
    """Render a textured mesh with a bounded in-process tiled rasterizer."""
    from img_sculptor.pipeline.raster import render
    meshes = [mesh] + ([eyes_mesh] if eyes_mesh is not None else [])
    if face_mesh is not None:
        if eyes_mesh is None:
            raise ValueError("Dedicated face previews require the eye mesh.")
        meshes.append(face_mesh)
    return render(meshes, base_rgb, yaw_deg, resolution, albedo_img, portrait=portrait,
                  lighting=lighting, closeup=closeup)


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
    # Keep the full arm span in a wide pose, as in the textured preview.
    focal = min(focal, .46*w/max(1e-8, np.max(np.abs(v_rot[:, 0]-cx)/dz)),
                .46*h/max(1e-8, np.max(np.abs(v_rot[:, 1]-cy)/dz)))
    px = (v_rot[:, 0] - cx) * (focal / dz) + w * 0.5
    py = h * 0.5 - (v_rot[:, 1] - cy) * (focal / dz)

    mask = np.zeros((h, w), dtype=bool)
    triangles = np.stack((px, py), axis=1)[faces[n_rot[:, 2] > -0.10]]
    if not len(triangles):
        return mask
    lower = np.floor(triangles.min(axis=1)).astype(int)
    upper = np.ceil(triangles.max(axis=1)).astype(int)
    for top in range(0, h, 16):
        for left in range(0, w, 16):
            bottom, right = min(h, top + 16), min(w, left + 16)
            ids = np.flatnonzero((lower[:, 0] < right) & (upper[:, 0] >= left) &
                                 (lower[:, 1] < bottom) & (upper[:, 1] >= top))
            if not len(ids):
                continue
            yy, xx = np.mgrid[top:bottom, left:right]
            x, y = xx.ravel()[None, :], yy.ravel()[None, :]
            covered = np.zeros(x.shape[1], dtype=bool)
            for start in range(0, len(ids), 128):
                t = triangles[ids[start:start + 128]]
                x0, y0 = t[:, 0, 0, None], t[:, 0, 1, None]
                x1, y1 = t[:, 1, 0, None], t[:, 1, 1, None]
                x2, y2 = t[:, 2, 0, None], t[:, 2, 1, None]
                denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                denominator = np.where(np.abs(denominator) < 1e-6, np.nan, denominator)
                b0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denominator
                b1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denominator
                b2 = 1.0 - b0 - b1
                covered |= np.any((b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4), axis=0)
            mask[top:bottom, left:right] = covered.reshape(bottom - top, right - left)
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
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_path)!r})
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'CYCLES'
scene.render.resolution_x = {w}
scene.render.resolution_y = {h}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
for obj in scene.objects:
    if obj.type == "MESH" and obj.name.lower() in {{"muscles", "skeleton"}}:
        obj.hide_render = True
target = Vector((0, 0, 0.95))
world = bpy.data.worlds.new("Studio background")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.12, 0.14, 0.18, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
scene.world = world
for location, energy, size in (
    ((2.2, -2.5, 2.8), 550, 3.0),
    ((-2.0, -1.5, 1.9), 380, 2.5),
    ((0.3, 2.5, 2.3), 560, 3.0),
):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.active_object
    light.data.energy = energy
    light.data.shape = "DISK"
    light.data.size = size
    light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add()
cam = bpy.context.active_object
scene.camera = cam
views = {{'front': 0.0, 'three_quarter': 35.0, 'side_profile': 90.0, 'back': 180.0}}
for name, yaw in views.items():
    r = math.radians(yaw)
    dist = 3.0
    cam.location = (math.sin(r)*dist, -math.cos(r)*dist, 1.05)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str({str(renders_dir)!r} + '/' + name + '.png')
    bpy.ops.render.render(write_still=True)
"""
    try:
        script_path.write_text(script, encoding="utf-8")
        subprocess.run(
            [blender_path, "--background", "--factory-startup", "--disable-autoexec",
             "--python-exit-code", "1", "--python", str(script_path)],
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
    eyes_mesh: Optional[trimesh.Trimesh] = None,
    face_mesh: Optional[trimesh.Trimesh] = None,
) -> Tuple[Dict[str, str], bool, str]:
    """Render front, 3/4, side profile, and back PNGs. Works fully with or without Blender."""
    renders_dir = output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    # Blender runs only when explicitly selected.
    if render_backend == "blender" and blender_path and glb_path and glb_path.is_file():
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
    for name, yaw in views.items():
        out_path = renders_dir / f"{name}.png"
        img = _render_mesh_view(skin_mesh, base_rgb, yaw_deg=yaw, resolution=resolution,
                                albedo_img=albedo_img, eyes_mesh=eyes_mesh, face_mesh=face_mesh)
        img.save(out_path)
        paths[name] = str(out_path)

    if eyes_mesh is not None and resolution[1] >= 768:
        portrait_path = renders_dir / "portrait.png"
        _render_mesh_view(skin_mesh, base_rgb, 0.0, resolution, albedo_img,
                          eyes_mesh=eyes_mesh, portrait=True, face_mesh=face_mesh,
                          lighting="portrait").save(portrait_path)
        paths["portrait"] = str(portrait_path)
    if face_mesh is not None and resolution[1] >= 1280:
        for name, light, focus in (("face_studio", "studio", True), ("face_sun", "sun", True),
                                   ("face_grazing", "grazing", True), ("face_mouth", "studio", "mouth")):
            path = renders_dir / f"{name}.png"
            _render_mesh_view(skin_mesh, base_rgb, 0., (768, 640), albedo_img,
                              eyes_mesh, portrait=True, face_mesh=face_mesh,
                              lighting=light, closeup=focus).save(path)
            paths[name] = str(path)
    return paths, False, "software_pbr"

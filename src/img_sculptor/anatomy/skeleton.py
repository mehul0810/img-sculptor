"""Procedural 3D human skeletal anatomy layer."""

from __future__ import annotations

import numpy as np
import trimesh

from img_sculptor.anatomy.proportions import AnatomicalLandmarks


def _bone_capsule(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, sections: int = 12) -> trimesh.Trimesh:
    """Create an anatomically tapered long bone between two 3D joint centers."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return trimesh.creation.icosphere(subdivisions=1, radius=r0)

    # Build tapered cylinder along Z then align to p1 - p0
    rings = 5
    z_vals = np.linspace(0.0, length, rings)
    # Epiphyses (ends) are slightly wider than diaphysis (shaft)
    radii = np.array([
        r0 * 1.15,
        r0 * 0.78,
        (r0 + r1) * 0.36,
        r1 * 0.78,
        r1 * 1.15,
    ])
    theta = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    verts = []
    for z, rad in zip(z_vals, radii):
        for t in theta:
            verts.append([rad * np.cos(t), rad * np.sin(t), z])
    # End caps
    verts.append([0.0, 0.0, -r0 * 0.35])
    verts.append([0.0, 0.0, length + r1 * 0.35])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    for r in range(rings - 1):
        for s in range(sections):
            s_next = (s + 1) % sections
            a = r * sections + s
            b = r * sections + s_next
            c = (r + 1) * sections + s_next
            d = (r + 1) * sections + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    bottom_idx = rings * sections
    top_idx = rings * sections + 1
    for s in range(sections):
        s_next = (s + 1) % sections
        faces.append([bottom_idx, s_next, s])
        base = (rings - 1) * sections
        faces.append([top_idx, base + s, base + s_next])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    rot = trimesh.geometry.align_vectors([0, 0, 1], vec / length)
    mesh.apply_transform(rot)
    mesh.apply_translation(p0)
    return mesh


def _ellipsoid(center: np.ndarray, radii: tuple[float, float, float], subdivisions: int = 2) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    m.vertices *= np.array(radii, dtype=np.float64)
    m.apply_translation(center)
    return m


def build_skeleton_mesh(lm: AnatomicalLandmarks) -> trimesh.Trimesh:
    """Build a multi-part anatomically proportioned human skeleton."""
    parts: list[trimesh.Trimesh] = []
    j = {k: np.array(v, dtype=np.float64) for k, v in lm.joints.items()}

    # 1. Cranium & mandible
    cranium_center = np.array([0.0, lm.y_eye + 0.08 * lm.head_height, -0.005])
    parts.append(_ellipsoid(cranium_center, (lm.head_width * 0.44, lm.head_height * 0.38, lm.head_depth * 0.45), 2))
    jaw_center = np.array([0.0, lm.y_chin + 0.14 * lm.head_height, 0.025])
    parts.append(_ellipsoid(jaw_center, (lm.head_width * 0.34, lm.head_height * 0.16, lm.head_depth * 0.32), 2))

    # 2. Spine (cervical, thoracic, lumbar vertebrae)
    spine_pts = np.linspace(j["pelvis"] + np.array([0, 0.02, -0.02]), j["neck"] + np.array([0, 0.03, -0.015]), 16)
    for idx, pt in enumerate(spine_pts):
        rad = 0.019 - 0.004 * (idx / len(spine_pts))
        parts.append(_ellipsoid(pt, (rad * 1.1, 0.014, rad), 1))

    # 3. Ribcage (10 pairs of ribs + sternum)
    rib_top = lm.y_neck_base - 0.025 * lm.total_height
    rib_bot = lm.y_navel + 0.035 * lm.total_height
    for i in range(8):
        t = i / 7.0
        y = rib_top * (1 - t) + rib_bot * t
        width_scale = 0.55 + 0.45 * np.sin(np.pi * (0.2 + 0.65 * t))
        rx = lm.half_chest * 0.78 * width_scale
        rz = lm.depth_chest * 0.40 * width_scale
        ring = trimesh.creation.torus(major_radius=1.0, minor_radius=0.08, major_sections=20, minor_sections=8)
        ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        ring.vertices[:, 0] *= rx
        ring.vertices[:, 2] *= rz
        ring.vertices[:, 1] *= 0.09
        ring.apply_translation([0.0, y, 0.0])
        parts.append(ring)

    # Sternum
    parts.append(_bone_capsule(
        np.array([0.0, lm.y_chest - 0.03, lm.depth_chest * 0.38]),
        np.array([0.0, lm.y_neck_base - 0.03, lm.depth_chest * 0.32]),
        0.015, 0.018, sections=8,
    ))

    # 4. Clavicles & Pelvis
    parts.append(_bone_capsule(j["clavicle_L"], j["shoulder_L"], 0.011, 0.013, 8))
    parts.append(_bone_capsule(j["clavicle_R"], j["shoulder_R"], 0.011, 0.013, 8))
    parts.append(_ellipsoid(j["pelvis"] + np.array([lm.half_hip * 0.42, 0.02, 0.0]), (lm.half_hip * 0.38, 0.065, 0.055), 2))
    parts.append(_ellipsoid(j["pelvis"] + np.array([-lm.half_hip * 0.42, 0.02, 0.0]), (lm.half_hip * 0.38, 0.065, 0.055), 2))

    # 5. Upper & Lower Limbs
    for side in ("L", "R"):
        parts.append(_bone_capsule(j[f"shoulder_{side}"], j[f"elbow_{side}"], 0.019, 0.017, 10))
        parts.append(_bone_capsule(j[f"elbow_{side}"], j[f"wrist_{side}"], 0.015, 0.012, 10))
        parts.append(_bone_capsule(j[f"hip_{side}"], j[f"knee_{side}"], 0.025, 0.023, 12))
        parts.append(_bone_capsule(j[f"knee_{side}"], j[f"ankle_{side}"], 0.022, 0.016, 12))
        # Foot skeletal arch
        ankle = j[f"ankle_{side}"]
        parts.append(_bone_capsule(
            ankle + np.array([0.0, -0.02, -0.02]),
            ankle + np.array([0.0, -0.035, 0.13]),
            0.018, 0.014, 8,
        ))

    combined = trimesh.util.concatenate(parts)
    combined.fix_normals()
    return combined

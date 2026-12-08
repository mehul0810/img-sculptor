"""Continuous watertight dermal human skin envelope with facial landmarks and eyeballs."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import trimesh

from img_sculptor.anatomy.proportions import AnatomicalLandmarks
from img_sculptor.core.schemas import AnatomyGenome


def _loft_tube(
    rings_pts: List[np.ndarray],
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> Tuple[trimesh.Trimesh, np.ndarray]:
    """Loft a list of (N, 3) cross-section rings into a watertight mesh with UV coordinates."""
    n_rings = len(rings_pts)
    n_sec = rings_pts[0].shape[0]
    verts = np.vstack(rings_pts)

    uvs = []
    for r in range(n_rings):
        v_coord = r / max(1, n_rings - 1)
        for s in range(n_sec):
            u_coord = s / n_sec
            uvs.append([u_coord, v_coord])

    faces = []
    for r in range(n_rings - 1):
        for s in range(n_sec):
            sn = (s + 1) % n_sec
            a = r * n_sec + s
            b = r * n_sec + sn
            c = (r + 1) * n_sec + sn
            d = (r + 1) * n_sec + s
            faces.append([a, b, c])
            faces.append([a, c, d])

    if cap_bottom:
        bot_center = rings_pts[0].mean(axis=0)
        bot_idx = len(verts)
        verts = np.vstack([verts, bot_center[None, :]])
        uvs.append([0.5, 0.0])
        for s in range(n_sec):
            sn = (s + 1) % n_sec
            faces.append([bot_idx, sn, s])

    if cap_top:
        top_center = rings_pts[-1].mean(axis=0)
        top_idx = len(verts)
        verts = np.vstack([verts, top_center[None, :]])
        uvs.append([0.5, 1.0])
        base = (n_rings - 1) * n_sec
        for s in range(n_sec):
            sn = (s + 1) % n_sec
            faces.append([top_idx, base + s, base + sn])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    mesh.fix_normals()
    return mesh, np.array(uvs, dtype=np.float64)


def _limb_tube(
    path_pts: List[np.ndarray],
    radii: List[Tuple[float, float]],
    sections: int = 20,
) -> Tuple[trimesh.Trimesh, np.ndarray]:
    """Loft an anatomical limb (arm or leg) along a 3D joint polyline."""
    rings: List[np.ndarray] = []
    theta = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    for i, (pt, (rx, rz)) in enumerate(zip(path_pts, radii)):
        if i == 0:
            tangent = path_pts[1] - path_pts[0]
        elif i == len(path_pts) - 1:
            tangent = path_pts[-1] - path_pts[-2]
        else:
            tangent = path_pts[i + 1] - path_pts[i - 1]
        norm = np.linalg.norm(tangent)
        tangent = tangent / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0])

        ref = np.array([0.0, 0.0, 1.0]) if abs(tangent[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        binorm = np.cross(tangent, ref)
        binorm /= np.linalg.norm(binorm) + 1e-8
        normal = np.cross(binorm, tangent)

        ring = np.array([
            pt + (rx * math.cos(t)) * binorm + (rz * math.sin(t)) * normal
            for t in theta
        ])
        rings.append(ring)

    return _loft_tube(rings, cap_bottom=True, cap_top=True)


def build_skin_and_eyes(
    lm: AnatomicalLandmarks,
    genome: AnatomyGenome,
    radial_segments: int = 36,
) -> Tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build the continuous human dermal skin envelope (with facial landmarks) and eyeballs."""
    theta = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False)
    mus = genome.muscle_mass
    fat = genome.body_fat
    defn = genome.muscle_definition

    # 1. Torso -> Neck -> Head continuous anatomical profile
    # Cross-sections from pelvis bottom (y_hip - 0.04) up to crown (y_crown)
    sections_spec = [
        # (y, rx, rz_front, rz_back, z_offset, tag)
        (lm.y_hip - 0.03, lm.half_hip * 0.72, lm.depth_pelvis * 0.44, lm.depth_pelvis * 0.56, 0.0, "pelvis_low"),
        (lm.y_hip + 0.02, lm.half_hip * 0.98, lm.depth_pelvis * 0.48, lm.depth_pelvis * 0.62, 0.0, "glutes"),
        (lm.y_pelvis_top, lm.half_hip * 0.92, lm.depth_pelvis * 0.46, lm.depth_pelvis * 0.50, 0.0, "iliac"),
        (lm.y_navel, lm.half_waist * 0.96, lm.depth_waist * 0.50, lm.depth_waist * 0.48, 0.005, "waist"),
        ((lm.y_navel + lm.y_chest) * 0.5, lm.half_chest * 0.88, lm.depth_chest * 0.49, lm.depth_chest * 0.47, 0.005, "ribs"),
        (lm.y_chest, lm.half_chest * 1.02, lm.depth_chest * 0.54, lm.depth_chest * 0.48, 0.005, "pectoral"),
        (lm.y_shoulder - 0.02, lm.half_shoulder * 0.82, lm.depth_chest * 0.45, lm.depth_chest * 0.45, 0.0, "clavicle"),
        (lm.y_neck_base, lm.head_width * 0.44, lm.head_depth * 0.36, lm.head_depth * 0.36, -0.005, "neck_base"),
        (lm.y_neck_base + 0.045, lm.head_width * 0.38, lm.head_depth * 0.33, lm.head_depth * 0.33, 0.0, "neck_mid"),
        (lm.y_chin, lm.head_width * 0.42 * (0.9 + 0.2 * genome.jaw_prominence), lm.head_depth * 0.42, lm.head_depth * 0.38, 0.015, "chin_jaw"),
        (lm.y_chin + 0.22 * lm.head_height, lm.head_width * 0.48, lm.head_depth * 0.47, lm.head_depth * 0.43, 0.015, "mouth"),
        (lm.y_chin + 0.38 * lm.head_height, lm.head_width * 0.50 * (0.94 + 0.12 * genome.cheekbone_prominence), lm.head_depth * 0.49, lm.head_depth * 0.46, 0.012, "cheeks_nose"),
        (lm.y_eye, lm.head_width * 0.50, lm.head_depth * 0.48, lm.head_depth * 0.48, 0.008, "eyes"),
        (lm.y_eye + 0.18 * lm.head_height, lm.head_width * 0.49, lm.head_depth * 0.49, lm.head_depth * 0.49, 0.002, "brow_forehead"),
        (lm.y_crown - 0.025, lm.head_width * 0.34, lm.head_depth * 0.36, lm.head_depth * 0.36, -0.005, "upper_cranium"),
        (lm.y_crown, lm.head_width * 0.10, lm.head_depth * 0.10, lm.head_depth * 0.10, -0.005, "crown"),
    ]

    torso_rings: List[np.ndarray] = []
    for y, rx, rzf, rzb, z_off, tag in sections_spec:
        ring = np.zeros((radial_segments, 3), dtype=np.float64)
        for i, th in enumerate(theta):
            cx = math.cos(th)
            sz = math.sin(th)
            rz = rzf if sz >= 0 else rzb
            x = rx * cx
            z = rz * sz + z_off

            # Anatomical surface sculpting
            if tag == "pectoral" and sz > 0.2:
                # Pectoral contour + sternum groove
                pec_lobe = math.exp(-((abs(cx) - 0.45) ** 2) / 0.10)
                z += (0.012 + 0.016 * mus) * pec_lobe * (1.0 - 0.5 * fat)
                if abs(cx) < 0.12:
                    z -= 0.008 * defn
            elif tag == "waist" and sz > 0.3:
                # Linea alba & rectus abdominis subtle relief
                abs_lobe = math.exp(-((abs(cx) - 0.22) ** 2) / 0.04)
                z += 0.009 * defn * mus * abs_lobe * (1.0 - fat)
                if abs(cx) < 0.06:
                    z -= 0.006 * defn * (1.0 - fat)
            elif tag == "glutes" and sz < -0.2:
                glute_lobe = math.exp(-((abs(cx) - 0.40) ** 2) / 0.12)
                z -= (0.014 + 0.018 * mus) * glute_lobe
            elif tag == "cheeks_nose" and sz > 0.2:
                # Nasal bridge & tip
                if abs(cx) < 0.14:
                    z += (0.018 + 0.014 * genome.nose_bridge_height) * math.cos(cx / 0.14 * math.pi * 0.5)
                # Cheekbones
                cheek = math.exp(-((abs(cx) - 0.55) ** 2) / 0.05)
                z += 0.010 * genome.cheekbone_prominence * cheek
            elif tag == "mouth" and sz > 0.2:
                # Lips protrusion
                if abs(cx) < 0.24:
                    z += (0.008 + 0.008 * genome.lip_fullness) * math.cos(cx / 0.24 * math.pi * 0.5)
            elif tag == "eyes" and sz > 0.2:
                # Orbital sockets indentation + nasal bridge
                if 0.18 < abs(cx) < 0.52:
                    z -= 0.012
                elif abs(cx) <= 0.14:
                    z += 0.010 * genome.nose_bridge_height

            ring[i] = [x, y, z]
        torso_rings.append(ring)

    torso_mesh, torso_uv = _loft_tube(torso_rings, cap_bottom=True, cap_top=True)

    # 2. Arms (L & R)
    j = {k: np.array(v, dtype=np.float64) for k, v in lm.joints.items()}
    arm_scale = 0.85 + 0.35 * mus + 0.25 * fat
    limb_meshes = []
    limb_uvs = []
    for sign, side in ((1.0, "L"), (-1.0, "R")):
        sh = j[f"shoulder_{side}"]
        el = j[f"elbow_{side}"]
        wr = j[f"wrist_{side}"]
        hand_tip = wr + (wr - el) * 0.42
        arm_pts = [
            sh + np.array([-sign * 0.015, 0.01, 0.0]),
            sh * 0.7 + el * 0.3,
            sh * 0.35 + el * 0.65,
            el,
            el * 0.65 + wr * 0.35,
            wr,
            wr * 0.55 + hand_tip * 0.45,
            hand_tip,
        ]
        arm_radii = [
            (0.052 * arm_scale, 0.050 * arm_scale),
            (0.046 * arm_scale, 0.044 * arm_scale),
            (0.042 * arm_scale, 0.040 * arm_scale),
            (0.034 * arm_scale, 0.032 * arm_scale),
            (0.036 * arm_scale, 0.033 * arm_scale),
            (0.026 * arm_scale, 0.022 * arm_scale),
            (0.034, 0.016),
            (0.012, 0.008),
        ]
        am, auv = _limb_tube(arm_pts, arm_radii, sections=max(16, radial_segments // 2))
        limb_meshes.append(am)
        limb_uvs.append(auv)

        # 3. Legs (L & R)
        hp = j[f"hip_{side}"]
        kn = j[f"knee_{side}"]
        ak = j[f"ankle_{side}"]
        foot_toe = ak + np.array([0.0, -0.025, 0.14])
        leg_scale = 0.86 + 0.34 * mus + 0.28 * fat
        leg_pts = [
            hp + np.array([0.0, 0.03, 0.0]),
            hp * 0.70 + kn * 0.30,
            hp * 0.30 + kn * 0.70,
            kn,
            kn * 0.65 + ak * 0.35,
            ak,
            ak + np.array([0.0, -0.03, 0.04]),
            foot_toe,
        ]
        leg_radii = [
            (0.078 * leg_scale, 0.080 * leg_scale),
            (0.072 * leg_scale, 0.074 * leg_scale),
            (0.058 * leg_scale, 0.058 * leg_scale),
            (0.048 * leg_scale, 0.048 * leg_scale),
            (0.052 * leg_scale, 0.054 * leg_scale),
            (0.034 * leg_scale, 0.036 * leg_scale),
            (0.040, 0.032),
            (0.024, 0.014),
        ]
        lm_mesh, lm_uv = _limb_tube(leg_pts, leg_radii, sections=max(16, radial_segments // 2))
        limb_meshes.append(lm_mesh)
        limb_uvs.append(lm_uv)

    all_meshes = [torso_mesh] + limb_meshes
    all_uvs = np.vstack([torso_uv] + limb_uvs)
    skin_mesh = trimesh.util.concatenate(all_meshes)
    skin_mesh.fix_normals()
    skin_mesh.visual = trimesh.visual.TextureVisuals(uv=all_uvs)

    # 4. Multi-part Eyeballs (positioned in orbital sockets, facing +Z)
    eye_r = lm.head_width * 0.088
    eye_x = lm.head_width * 0.21
    eye_z = lm.head_depth * 0.44
    eyes = []
    for sign in (1.0, -1.0):
        eb = trimesh.creation.uv_sphere(radius=eye_r, count=[16, 16])
        # Align sphere pole (+Z) for iris UV mapping
        eb.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        eb.apply_translation([sign * eye_x, lm.y_eye, eye_z])
        eyes.append(eb)
    eyes_mesh = trimesh.util.concatenate(eyes)
    eyes_mesh.fix_normals()

    return skin_mesh, eyes_mesh

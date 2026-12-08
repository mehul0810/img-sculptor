"""Procedural 3D superficial human musculature layer."""

from __future__ import annotations

import numpy as np
import trimesh

from img_sculptor.anatomy.proportions import AnatomicalLandmarks
from img_sculptor.core.schemas import AnatomyGenome


def _muscle_belly(
    p0: np.ndarray,
    p1: np.ndarray,
    rx: float,
    rz: float,
    sections: int = 14,
) -> trimesh.Trimesh:
    """Create a spindle-shaped muscle belly between origin p0 and insertion p1."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return trimesh.creation.icosphere(subdivisions=1, radius=max(rx, rz))

    rings = 7
    z_vals = np.linspace(0.0, length, rings)
    t_vals = np.linspace(0.0, 1.0, rings)
    # Smooth anatomical spindle profile (tendon -> belly -> tendon)
    profile = np.sin(np.pi * t_vals) ** 0.75 * 0.88 + 0.12
    theta = np.linspace(0, 2 * np.pi, sections, endpoint=False)

    verts = []
    for z, p in zip(z_vals, profile):
        for th in theta:
            verts.append([rx * p * np.cos(th), rz * p * np.sin(th), z])
    verts.append([0.0, 0.0, -0.005])
    verts.append([0.0, 0.0, length + 0.005])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    for r in range(rings - 1):
        for s in range(sections):
            sn = (s + 1) % sections
            a = r * sections + s
            b = r * sections + sn
            c = (r + 1) * sections + sn
            d = (r + 1) * sections + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    bot = rings * sections
    top = rings * sections + 1
    for s in range(sections):
        sn = (s + 1) % sections
        faces.append([bot, sn, s])
        base = (rings - 1) * sections
        faces.append([top, base + s, base + sn])

    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    rot = trimesh.geometry.align_vectors([0, 0, 1], vec / length)
    m.apply_transform(rot)
    m.apply_translation(p0)
    return m


def build_musculature_mesh(lm: AnatomicalLandmarks, genome: AnatomyGenome) -> trimesh.Trimesh:
    """Build superficial human muscle groups scaled by muscle_mass & definition."""
    parts: list[trimesh.Trimesh] = []
    j = {k: np.array(v, dtype=np.float64) for k, v in lm.joints.items()}
    m_scale = 0.72 + 0.58 * genome.muscle_mass

    for sign, side in ((1.0, "L"), (-1.0, "R")):
        sh = j[f"shoulder_{side}"]
        el = j[f"elbow_{side}"]
        wr = j[f"wrist_{side}"]
        hp = j[f"hip_{side}"]
        kn = j[f"knee_{side}"]
        ak = j[f"ankle_{side}"]

        # Pectoralis major
        parts.append(_muscle_belly(
            np.array([sign * 0.02, lm.y_chest + 0.02, lm.depth_chest * 0.40]),
            sh + np.array([0.0, -0.02, 0.02]),
            0.055 * m_scale, 0.032 * m_scale,
        ))
        # Deltoid
        parts.append(_muscle_belly(
            sh + np.array([0.0, 0.025, 0.0]),
            sh * 0.65 + el * 0.35,
            0.044 * m_scale, 0.042 * m_scale,
        ))
        # Biceps & Triceps
        parts.append(_muscle_belly(
            sh + np.array([0.0, -0.02, 0.015]),
            el + np.array([0.0, 0.02, 0.015]),
            0.030 * m_scale, 0.028 * m_scale,
        ))
        parts.append(_muscle_belly(
            sh + np.array([0.0, -0.02, -0.02]),
            el + np.array([0.0, 0.02, -0.02]),
            0.032 * m_scale, 0.028 * m_scale,
        ))
        # Forearm flexors/extensors
        parts.append(_muscle_belly(
            el + np.array([0.0, -0.01, 0.01]),
            wr + np.array([0.0, 0.02, 0.0]),
            0.028 * m_scale, 0.026 * m_scale,
        ))

        # Trapezius & Latissimus dorsi
        parts.append(_muscle_belly(
            np.array([0.0, lm.y_neck_base + 0.03, -0.035]),
            sh + np.array([0.0, 0.015, -0.02]),
            0.045 * m_scale, 0.025 * m_scale,
        ))
        parts.append(_muscle_belly(
            np.array([sign * 0.03, lm.y_navel + 0.03, -0.045]),
            sh + np.array([0.0, -0.05, -0.02]),
            0.055 * m_scale, 0.026 * m_scale,
        ))

        # Rectus abdominis (3 paired segments per side)
        for seg in range(3):
            y0 = lm.y_chest - 0.04 - seg * 0.055
            y1 = y0 - 0.045
            parts.append(_muscle_belly(
                np.array([sign * 0.032, y0, lm.depth_waist * 0.42]),
                np.array([sign * 0.030, y1, lm.depth_waist * 0.42]),
                0.026 * m_scale, 0.018 * m_scale,
            ))

        # Gluteus maximus
        parts.append(_muscle_belly(
            np.array([sign * 0.03, lm.y_hip + 0.05, -0.05]),
            hp + np.array([sign * 0.02, -0.03, -0.055]),
            0.068 * m_scale, 0.052 * m_scale,
        ))

        # Quadriceps & Hamstrings
        parts.append(_muscle_belly(
            hp + np.array([0.0, -0.02, 0.02]),
            kn + np.array([0.0, 0.03, 0.02]),
            0.054 * m_scale, 0.048 * m_scale,
        ))
        parts.append(_muscle_belly(
            hp + np.array([0.0, -0.03, -0.025]),
            kn + np.array([0.0, 0.03, -0.02]),
            0.046 * m_scale, 0.042 * m_scale,
        ))

        # Gastrocnemius (calf)
        parts.append(_muscle_belly(
            kn + np.array([0.0, -0.03, -0.02]),
            kn * 0.35 + ak * 0.65 + np.array([0.0, 0.0, -0.02]),
            0.040 * m_scale, 0.038 * m_scale,
        ))

    combined = trimesh.util.concatenate(parts)
    combined.fix_normals()
    return combined

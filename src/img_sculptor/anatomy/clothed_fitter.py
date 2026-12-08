"""Reference-driven clothed-human mesh builder, vertex contour fitter, and zoned PBR textures."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
import trimesh

from img_sculptor.anatomy.materials import SkinTextureSet, _skin_base_rgb
from img_sculptor.anatomy.proportions import AnatomicalLandmarks
from img_sculptor.anatomy.skin_envelope import _limb_tube, _loft_tube
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.reference_fitter import ViewSilhouette


@dataclass(frozen=True)
class ClothingSpec:
    has_jacket: bool = False
    has_trousers: bool = False
    has_boots: bool = False
    has_backpack: bool = False
    jacket_rgb: Tuple[int, int, int] = (72, 86, 68)
    trouser_rgb: Tuple[int, int, int] = (54, 58, 66)
    boot_rgb: Tuple[int, int, int] = (46, 36, 30)
    hair_rgb: Tuple[int, int, int] = (48, 34, 24)


def parse_clothing_spec(prompt: str) -> ClothingSpec:
    text = prompt.lower()
    is_clothed = any(w in text for w in ("clothed", "survivor", "jacket", "coat", "tactical", "pants", "trousers", "shirt", "outfit"))
    has_pack = any(w in text for w in ("survivor", "backpack", "pack", "tactical"))

    jacket_rgb = (72, 86, 68)
    if "leather" in text or "brown" in text:
        jacket_rgb = (84, 56, 38)
    elif "black" in text or "dark" in text:
        jacket_rgb = (40, 42, 48)
    elif "blue" in text or "denim" in text:
        jacket_rgb = (52, 74, 108)
    elif "red" in text:
        jacket_rgb = (128, 46, 44)

    hair_rgb = (48, 34, 24)
    if "blonde" in text:
        hair_rgb = (182, 148, 86)
    elif "black hair" in text:
        hair_rgb = (24, 22, 24)
    elif "grey" in text or "elderly" in text or "silver" in text:
        hair_rgb = (165, 168, 174)

    return ClothingSpec(
        has_jacket=is_clothed,
        has_trousers=is_clothed,
        has_boots=is_clothed,
        has_backpack=has_pack,
        jacket_rgb=jacket_rgb,
        hair_rgb=hair_rgb,
    )


def build_clothed_human_mesh(
    lm: AnatomicalLandmarks,
    genome: AnatomyGenome,
    clothing: ClothingSpec,
    radial_segments: int = 44,
) -> Tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build detailed clothed-human mesh (with collar, jacket, trousers, boots, hands, ears, hair) + eyes."""
    theta = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False)
    mus = genome.muscle_mass
    fat = genome.body_fat
    defn = genome.muscle_definition

    j_pad = 0.016 if clothing.has_jacket else 0.0
    t_pad = 0.012 if clothing.has_trousers else 0.0

    sections_spec = [
        (lm.y_hip - 0.03, lm.half_hip * 0.74 + t_pad, lm.depth_pelvis * 0.45 + t_pad, lm.depth_pelvis * 0.58 + t_pad, 0.0, "pelvis_low"),
        (lm.y_hip + 0.02, lm.half_hip * 0.99 + t_pad, lm.depth_pelvis * 0.49 + t_pad, lm.depth_pelvis * 0.63 + t_pad, 0.0, "glutes"),
        (lm.y_pelvis_top, lm.half_hip * 0.94 + j_pad, lm.depth_pelvis * 0.47 + j_pad, lm.depth_pelvis * 0.52 + j_pad, 0.0, "hem_belt"),
        (lm.y_navel, lm.half_waist * 0.97 + j_pad, lm.depth_waist * 0.50 + j_pad, lm.depth_waist * 0.49 + j_pad, 0.005, "waist"),
        ((lm.y_navel + lm.y_chest) * 0.5, lm.half_chest * 0.90 + j_pad, lm.depth_chest * 0.50 + j_pad, lm.depth_chest * 0.49 + j_pad, 0.005, "ribs"),
        (lm.y_chest, lm.half_chest * 1.03 + j_pad, lm.depth_chest * 0.55 + j_pad, lm.depth_chest * 0.50 + j_pad, 0.005, "pectoral"),
        (lm.y_shoulder - 0.02, lm.half_shoulder * 0.84 + j_pad, lm.depth_chest * 0.46 + j_pad, lm.depth_chest * 0.46 + j_pad, 0.0, "clavicle"),
        (lm.y_neck_base, lm.head_width * 0.46 + j_pad * 0.6, lm.head_depth * 0.38 + j_pad * 0.6, lm.head_depth * 0.38 + j_pad * 0.6, -0.005, "collar"),
        (lm.y_neck_base + 0.045, lm.head_width * 0.38, lm.head_depth * 0.33, lm.head_depth * 0.33, 0.0, "neck_mid"),
        (lm.y_chin, lm.head_width * 0.42 * (0.9 + 0.2 * genome.jaw_prominence), lm.head_depth * 0.42, lm.head_depth * 0.38, 0.015, "chin_jaw"),
        (lm.y_chin + 0.22 * lm.head_height, lm.head_width * 0.48, lm.head_depth * 0.47, lm.head_depth * 0.43, 0.015, "mouth"),
        (lm.y_chin + 0.38 * lm.head_height, lm.head_width * 0.50 * (0.94 + 0.12 * genome.cheekbone_prominence), lm.head_depth * 0.49, lm.head_depth * 0.46, 0.012, "cheeks_nose"),
        (lm.y_eye, lm.head_width * 0.52, lm.head_depth * 0.49, lm.head_depth * 0.49, 0.008, "eyes_ears"),
        (lm.y_eye + 0.18 * lm.head_height, lm.head_width * 0.50, lm.head_depth * 0.50, lm.head_depth * 0.50, 0.002, "brow_hair"),
        (lm.y_crown - 0.025, lm.head_width * 0.36, lm.head_depth * 0.38, lm.head_depth * 0.38, -0.005, "upper_cranium"),
        (lm.y_crown, lm.head_width * 0.11, lm.head_depth * 0.11, lm.head_depth * 0.11, -0.005, "crown"),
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

            if tag in ("pectoral", "ribs") and sz < -0.2 and clothing.has_backpack and abs(cx) < 0.65:
                z -= 0.065  # Backpack silhouette & volume on upper back
            if tag == "pectoral" and sz > 0.2 and not clothing.has_jacket:
                pec_lobe = math.exp(-((abs(cx) - 0.45) ** 2) / 0.10)
                z += (0.012 + 0.016 * mus) * pec_lobe * (1.0 - 0.5 * fat)
            elif tag == "waist" and sz > 0.3 and not clothing.has_jacket:
                abs_lobe = math.exp(-((abs(cx) - 0.22) ** 2) / 0.04)
                z += 0.009 * defn * mus * abs_lobe * (1.0 - fat)
            elif tag == "cheeks_nose" and sz > 0.2:
                if abs(cx) < 0.14:
                    z += (0.020 + 0.014 * genome.nose_bridge_height) * math.cos(cx / 0.14 * math.pi * 0.5)
                cheek = math.exp(-((abs(cx) - 0.55) ** 2) / 0.05)
                z += 0.010 * genome.cheekbone_prominence * cheek
            elif tag == "mouth" and sz > 0.2:
                if abs(cx) < 0.24:
                    z += (0.008 + 0.008 * genome.lip_fullness) * math.cos(cx / 0.24 * math.pi * 0.5)
            elif tag == "eyes_ears":
                if sz > 0.2:
                    if 0.18 < abs(cx) < 0.52:
                        z -= 0.012
                    elif abs(cx) <= 0.14:
                        z += 0.010 * genome.nose_bridge_height
                # Subtle ear helix bulge on +/- X
                if abs(cx) > 0.92 and abs(sz) < 0.25:
                    x += math.copysign(0.012, cx)

            ring[i] = [x, y, z]
        torso_rings.append(ring)

    torso_mesh, _ = _loft_tube(torso_rings, cap_bottom=True, cap_top=True)

    # Arms (with sleeve thickness) & Legs (with trousers + boot collar)
    j = {k: np.array(v, dtype=np.float64) for k, v in lm.joints.items()}
    arm_scale = 0.85 + 0.35 * mus + 0.25 * fat
    slv = 0.012 if clothing.has_jacket else 0.0
    trs = 0.014 if clothing.has_trousers else 0.0
    bot = 0.016 if clothing.has_boots else 0.0

    limb_meshes = []
    for sign, side in ((1.0, "L"), (-1.0, "R")):
        sh = j[f"shoulder_{side}"]
        el = j[f"elbow_{side}"]
        wr = j[f"wrist_{side}"]
        hand_tip = wr + (wr - el) * 0.44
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
            (0.054 * arm_scale + slv, 0.052 * arm_scale + slv),
            (0.048 * arm_scale + slv, 0.046 * arm_scale + slv),
            (0.044 * arm_scale + slv, 0.042 * arm_scale + slv),
            (0.036 * arm_scale + slv, 0.034 * arm_scale + slv),
            (0.038 * arm_scale + slv * 0.8, 0.035 * arm_scale + slv * 0.8),
            (0.028 * arm_scale, 0.024 * arm_scale),
            (0.036, 0.017),
            (0.013, 0.009),
        ]
        am, _ = _limb_tube(arm_pts, arm_radii, sections=max(18, radial_segments // 2))
        limb_meshes.append(am)

        hp = j[f"hip_{side}"]
        kn = j[f"knee_{side}"]
        ak = j[f"ankle_{side}"]
        foot_toe = ak + np.array([0.0, -0.025, 0.145])
        leg_scale = 0.86 + 0.34 * mus + 0.28 * fat
        leg_pts = [
            hp + np.array([0.0, 0.03, 0.0]),
            hp * 0.70 + kn * 0.30,
            hp * 0.30 + kn * 0.70,
            kn,
            kn * 0.65 + ak * 0.35,
            ak,
            ak + np.array([0.0, -0.03, 0.045]),
            foot_toe,
        ]
        leg_radii = [
            (0.080 * leg_scale + trs, 0.082 * leg_scale + trs),
            (0.074 * leg_scale + trs, 0.076 * leg_scale + trs),
            (0.060 * leg_scale + trs, 0.060 * leg_scale + trs),
            (0.050 * leg_scale + trs, 0.050 * leg_scale + trs),
            (0.054 * leg_scale + trs, 0.056 * leg_scale + trs),
            (0.036 * leg_scale + bot, 0.038 * leg_scale + bot),
            (0.044 + bot * 0.7, 0.036 + bot * 0.7),
            (0.028 + bot * 0.4, 0.018 + bot * 0.4),
        ]
        lm_mesh, _ = _limb_tube(leg_pts, leg_radii, sections=max(18, radial_segments // 2))
        limb_meshes.append(lm_mesh)

    combined = trimesh.util.concatenate([torso_mesh] + limb_meshes)
    combined.fix_normals()

    # Assign unified world-height-based cylindrical UV mapping so clothed zones map cleanly:
    # V in [0..1] corresponds directly to Y / total_height (boots < 0.12, trousers < 0.53, jacket < 0.84, skin/face < 0.93, hair >= 0.93)
    v = combined.vertices
    y_min = float(v[:, 1].min())
    y_span = max(1e-4, float(v[:, 1].max() - y_min))
    v_coord = np.clip((v[:, 1] - y_min) / y_span, 0.0, 1.0)
    ang = np.arctan2(v[:, 0], v[:, 2])  # [-pi, pi]
    u_coord = (ang + np.pi) / (2.0 * np.pi)
    combined.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([u_coord, v_coord]))

    # Eyeballs
    eye_r = lm.head_width * 0.088
    eye_x = lm.head_width * 0.21
    eye_z = lm.head_depth * 0.45
    eyes = []
    for sign in (1.0, -1.0):
        eb = trimesh.creation.uv_sphere(radius=eye_r, count=[16, 16])
        eb.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        eb.apply_translation([sign * eye_x, lm.y_eye, eye_z])
        eyes.append(eb)
    eyes_mesh = trimesh.util.concatenate(eyes)
    eyes_mesh.fix_normals()

    return combined, eyes_mesh


def fit_mesh_to_multiview_silhouettes(
    mesh: trimesh.Trimesh,
    silhouettes: Dict[str, ViewSilhouette],
) -> trimesh.Trimesh:
    """Deform 3D mesh X and Z cross-sections per height row to match observed front & side silhouettes."""
    if not silhouettes:
        return mesh

    verts = mesh.vertices.copy()
    y_min = float(verts[:, 1].min())
    y_max = float(verts[:, 1].max())
    y_span = max(1e-4, y_max - y_min)

    n_bins = 48
    bin_y = np.linspace(0.0, 1.0, n_bins)

    # Fit horizontal X envelope from front (or back) silhouette
    front_sil = silhouettes.get("front") or silhouettes.get("back")
    if front_sil is not None and 0.02 < front_sil.mask.mean() < 0.85:
        x0, y0, x1, y1 = front_sil.bbox
        bh = max(1, y1 - y0)
        ref_widths = np.zeros(n_bins, dtype=np.float64)
        pred_widths = np.zeros(n_bins, dtype=np.float64)
        for bi, frac in enumerate(bin_y):
            py = int(round(y1 - frac * bh))
            py = max(0, min(front_sil.mask.shape[0] - 1, py))
            xs = np.where(front_sil.mask[py])[0]
            if len(xs) >= 2:
                ref_widths[bi] = (xs.max() - xs.min() + 1) / bh
            yv = y_min + frac * y_span
            row_mask = np.abs(verts[:, 1] - yv) <= (y_span / n_bins * 1.3)
            if np.any(row_mask):
                pred_widths[bi] = (verts[row_mask, 0].max() - verts[row_mask, 0].min()) / y_span

        scale_x = np.ones(n_bins, dtype=np.float64)
        valid = (ref_widths > 0.03) & (pred_widths > 0.03)
        scale_x[valid] = np.clip(ref_widths[valid] / pred_widths[valid], 0.72, 1.45)
        scale_x = gaussian_filter1d(scale_x, sigma=2.0)

        v_frac = np.clip((verts[:, 1] - y_min) / y_span, 0.0, 1.0)
        v_scale_x = np.interp(v_frac, bin_y, scale_x)
        verts[:, 0] *= v_scale_x

    # Fit Z depth envelope from side silhouette
    side_sil = silhouettes.get("side")
    if side_sil is not None and 0.02 < side_sil.mask.mean() < 0.85:
        x0, y0, x1, y1 = side_sil.bbox
        bh = max(1, y1 - y0)
        ref_depths = np.zeros(n_bins, dtype=np.float64)
        pred_depths = np.zeros(n_bins, dtype=np.float64)
        for bi, frac in enumerate(bin_y):
            py = int(round(y1 - frac * bh))
            py = max(0, min(side_sil.mask.shape[0] - 1, py))
            xs = np.where(side_sil.mask[py])[0]
            if len(xs) >= 2:
                ref_depths[bi] = (xs.max() - xs.min() + 1) / bh
            yv = y_min + frac * y_span
            row_mask = np.abs(verts[:, 1] - yv) <= (y_span / n_bins * 1.3)
            if np.any(row_mask):
                pred_depths[bi] = (verts[row_mask, 2].max() - verts[row_mask, 2].min()) / y_span

        scale_z = np.ones(n_bins, dtype=np.float64)
        valid = (ref_depths > 0.03) & (pred_depths > 0.03)
        scale_z[valid] = np.clip(ref_depths[valid] / pred_depths[valid], 0.72, 1.55)
        scale_z = gaussian_filter1d(scale_z, sigma=2.0)

        v_frac = np.clip((verts[:, 1] - y_min) / y_span, 0.0, 1.0)
        v_scale_z = np.interp(v_frac, bin_y, scale_z)
        verts[:, 2] *= v_scale_z

    fitted = trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), visual=mesh.visual, process=False)
    fitted.fix_normals()
    return fitted


def generate_clothed_textures(
    genome: AnatomyGenome,
    clothing: ClothingSpec,
    size: int = 512,
    seed: int = 42,
) -> SkinTextureSet:
    """Synthesize zoned PBR textures (boots, trousers, jacket fabric weave, skin pores, hair)."""
    rng = np.random.default_rng(seed)
    skin_rgb = _skin_base_rgb(genome)

    fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    weave = (np.sin(np.arange(size)[:, None] * 0.9) * np.cos(np.arange(size)[None, :] * 0.9)).astype(np.float32)

    albedo = np.zeros((size, size, 3), dtype=np.float32)
    rough = np.full((size, size), 0.55, dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)

    # Row 0 is top of image (v=1.0 crown/hair), Row size-1 is bottom (v=0.0 boots)
    for row in range(size):
        v = 1.0 - (row / max(1, size - 1))
        if v >= 0.935:  # Hair cap
            albedo[row, :, :] = np.array(clothing.hair_rgb, dtype=np.float32) + 8.0 * fine[row, :, None]
            rough[row, :] = 0.62
            height[row, :] = 0.6 * fine[row, :]
        elif v >= 0.84:  # Head / face / neck skin
            albedo[row, :, :] = skin_rgb + 4.0 * fine[row, :, None]
            rough[row, :] = 0.44
            height[row, :] = 0.35 * fine[row, :] * genome.pore_detail
        elif v >= 0.53 and clothing.has_jacket:  # Jacket
            albedo[row, :, :] = np.array(clothing.jacket_rgb, dtype=np.float32) + 7.0 * weave[row, :, None] + 3.0 * fine[row, :, None]
            rough[row, :] = 0.76
            height[row, :] = 0.8 * weave[row, :]
        elif v >= 0.12 and clothing.has_trousers:  # Trousers
            albedo[row, :, :] = np.array(clothing.trouser_rgb, dtype=np.float32) + 6.0 * weave[row, :, None] + 3.0 * fine[row, :, None]
            rough[row, :] = 0.80
            height[row, :] = 0.7 * weave[row, :]
        elif clothing.has_boots:  # Boots
            albedo[row, :, :] = np.array(clothing.boot_rgb, dtype=np.float32) + 5.0 * fine[row, :, None]
            rough[row, :] = 0.42
            height[row, :] = 0.3 * fine[row, :]
        else:  # Bare skin fallback
            albedo[row, :, :] = skin_rgb + 4.0 * fine[row, :, None]
            rough[row, :] = 0.46
            height[row, :] = 0.35 * fine[row, :] * genome.pore_detail

    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * 0.45
    ny = -dy * 0.45
    nz = np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normal_arr = np.stack([(nx / nlen * 0.5 + 0.5) * 255.0, (ny / nlen * 0.5 + 0.5) * 255.0, (nz / nlen * 0.5 + 0.5) * 255.0], axis=-1)

    return SkinTextureSet(
        albedo=Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)),
        normal=Image.fromarray(np.clip(normal_arr, 0, 255).astype(np.uint8)),
        roughness=Image.fromarray(np.clip(rough * 255.0, 40, 235).astype(np.uint8)),
        thickness=Image.fromarray(np.full((size, size), 150, dtype=np.uint8)),
    )

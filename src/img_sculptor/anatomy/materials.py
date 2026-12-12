"""Procedural PBR material and texture synthesis for human skin, eyes, bone, and muscle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image
import trimesh

from img_sculptor.core.schemas import AnatomyGenome


@dataclass
class SkinTextureSet:
    albedo: Image.Image
    normal: Image.Image
    roughness: Image.Image
    thickness: Image.Image
    metallic: Image.Image | None = None


_IRIS_RGB = {
    "hazel": (118, 98, 52),
    "brown": (82, 50, 30),
    "blue": (62, 114, 168),
    "green": (66, 122, 82),
    "amber": (158, 102, 34),
    "grey": (118, 130, 138),
}


def _skin_base_rgb(genome: AnatomyGenome) -> np.ndarray:
    """Compute physically plausible human dermal base RGB from melanin & undertone."""
    mel = genome.skin_melanin  # 0 (fair) .. 1 (deep)
    warm = genome.skin_undertone_warmth  # 0 (cool) .. 1 (warm/olive)
    # Fair -> medium -> deep nonlinear melanin curve
    r = 238 - 148 * (mel ** 1.15) + 10 * (warm - 0.5)
    g = 204 - 144 * (mel ** 1.10) + 8 * (warm - 0.5)
    b = 182 - 142 * (mel ** 1.05) - 12 * (warm - 0.5)
    return np.clip(np.array([r, g, b], dtype=np.float32), 25.0, 248.0)


def generate_skin_textures(genome: AnatomyGenome, size: int = 512, seed: int = 42) -> SkinTextureSet:
    """Synthesize seamless procedural PBR human skin maps (albedo, micro-normal, roughness, thickness)."""
    rng = np.random.default_rng(seed)
    base = _skin_base_rgb(genome)

    # Multi-octave organic skin noise (pores + capillary/hemoglobin mottling + freckles)
    fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    coarse_grid = rng.normal(0.0, 1.0, (max(8, size // 16), max(8, size // 16))).astype(np.float32)
    coarse = np.array(
        Image.fromarray(coarse_grid).resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    med_grid = rng.normal(0.0, 1.0, (max(16, size // 4), max(16, size // 4))).astype(np.float32)
    med = np.array(
        Image.fromarray(med_grid).resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )

    pore_amp = 0.03 + 0.08 * genome.pore_detail
    # Albedo: subtle hemoglobin redness mottling + pore darkening
    albedo_arr = np.empty((size, size, 3), dtype=np.float32)
    albedo_arr[..., 0] = base[0] + 6.0 * coarse + 2.5 * med - 5.0 * pore_amp * np.maximum(fine, 0.0)
    albedo_arr[..., 1] = base[1] + 2.5 * coarse - 1.5 * med - 6.0 * pore_amp * np.maximum(fine, 0.0)
    albedo_arr[..., 2] = base[2] + 1.5 * coarse - 2.0 * med - 5.5 * pore_amp * np.maximum(fine, 0.0)
    albedo_img = Image.fromarray(np.clip(albedo_arr, 0, 255).astype(np.uint8))

    # Micro-normal map from pore & fine-crease heightfield
    age_factor = (genome.age_years - 20.0) / 65.0
    height = 0.55 * med * (0.3 + 0.7 * age_factor) + 0.45 * fine * genome.pore_detail
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    strength = 0.25 + 0.45 * genome.pore_detail
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normal_arr = np.stack([
        (nx / norm_len * 0.5 + 0.5) * 255.0,
        (ny / norm_len * 0.5 + 0.5) * 255.0,
        (nz / norm_len * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    normal_img = Image.fromarray(np.clip(normal_arr, 0, 255).astype(np.uint8))

    # Roughness map: natural human skin ~0.38..0.62 with pore micro-variation
    rough_base = 0.46 + 0.08 * age_factor
    rough_arr = (rough_base + 0.07 * med + 0.04 * fine * genome.pore_detail) * 255.0
    rough_img = Image.fromarray(np.clip(rough_arr, 40, 230).astype(np.uint8))

    # Subsurface thickness map
    thick_val = (0.45 + 0.40 * genome.subsurface_scattering + 0.10 * coarse) * 255.0
    thick_img = Image.fromarray(np.clip(thick_val, 20, 250).astype(np.uint8))

    return SkinTextureSet(
        albedo=albedo_img,
        normal=normal_img,
        roughness=rough_img,
        thickness=thick_img,
    )


def create_skin_material(genome: AnatomyGenome, textures: SkinTextureSet) -> trimesh.visual.material.PBRMaterial:
    """Create a glTF-compatible PBRMaterial for human skin."""
    return trimesh.visual.material.PBRMaterial(
        name="human_skin_pbr",
        baseColorTexture=textures.albedo,
        normalTexture=textures.normal,
        metallicRoughnessTexture=Image.merge("RGB", (
            Image.new("L", textures.roughness.size, 255),
            textures.roughness,
            textures.metallic or Image.new("L", textures.roughness.size, 0),
        )),
        metallicFactor=1.0 if textures.metallic is not None else 0.0,
        roughnessFactor=1.0,
        doubleSided=False,
    )


def create_eye_material(genome: AnatomyGenome) -> trimesh.visual.material.PBRMaterial:
    """Create a glossy wet ocular PBR material with procedural iris."""
    rgb = _IRIS_RGB.get(genome.iris_hue.lower(), _IRIS_RGB["hazel"])
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2.0, size / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2.0)

    tex = np.full((size, size, 3), 242, dtype=np.float32)  # sclera
    # Darken the sclera around the canthi and under the upper eyelid.
    shade = np.clip(.86 - .29*r**2 - .54*np.maximum(0, (cy-yy)/cy), .40, 1)
    tex[...] = shade[..., None]*np.array([203, 196, 191])

    iris_mask = r < 0.445
    pupil_mask = r < 0.20
    limbus_mask = (r >= 0.40) & (r < 0.455)

    theta = np.arctan2(yy - cy, xx - cx)
    fibers = (.77 + .10*np.sin(theta*37 + r*24) + .08*np.sin(theta*68-r*7)
              + .075*np.sin(theta*21 + r*14)) * np.clip(1+.33*(yy-cy)/cy, .65, 1.3)

    for c in range(3):
        tex[..., c] = np.where(iris_mask, rgb[c] * fibers, tex[..., c])
        tex[..., c] = np.where(limbus_mask, rgb[c] * 0.45, tex[..., c])
        tex[..., c] = np.where(pupil_mask, 10.0, tex[..., c])

    img = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8))
    return trimesh.visual.material.PBRMaterial(
        name="human_eye_pbr",
        baseColorTexture=img,
        metallicFactor=0.0,
        roughnessFactor=0.08,
    )


def create_skeleton_material() -> trimesh.visual.material.PBRMaterial:
    return trimesh.visual.material.PBRMaterial(
        name="human_bone_pbr",
        baseColorFactor=[226, 218, 198, 255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )


def create_muscle_material() -> trimesh.visual.material.PBRMaterial:
    return trimesh.visual.material.PBRMaterial(
        name="human_muscle_pbr",
        baseColorFactor=[162, 46, 44, 255],
        metallicFactor=0.0,
        roughnessFactor=0.44,
    )

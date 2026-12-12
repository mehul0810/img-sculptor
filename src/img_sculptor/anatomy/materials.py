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
    "hazel": (100, 85, 54),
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
    """Generate a local eye texture with a soft limbus and fine iris fibres.

    Both eyes deliberately use the same generated texture and optical UV origin.
    It is an anatomical prior and does not claim a reference match.
    """
    from PIL import ImageDraw, ImageFilter
    from scipy.ndimage import gaussian_filter1d

    rgb = np.asarray(_IRIS_RGB.get(genome.iris_hue.lower(), _IRIS_RGB["hazel"]), dtype=np.float32)
    size = 1024
    yy, xx = np.indices((size, size), dtype=np.float32)
    x, y = (xx+.5)/(size*.5)-1, (yy+.5)/(size*.5)-1
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    rng = np.random.default_rng(1229)
    # Bend fibres with radial variation instead of extending straight rays
    # from pupil to limbus. Angular sampling remains continuous at the wrap.
    warped_theta = theta + .035*np.sin(16*r+theta*3) + .014*np.sin(36*r+theta*7)
    angle = ((warped_theta+np.pi) * (4096/(2*np.pi))) % 4096
    index = angle.astype(np.int32)
    frac = angle-index
    def angular(sigma):
        signal = gaussian_filter1d(rng.normal(size=4096), sigma, mode='wrap')
        signal /= max(float(np.std(signal)), 1e-6)
        return (signal[index]*(1-frac) + signal[(index+1)%4096]*frac).astype(np.float32)

    broad, fine, filaments = angular(70), angular(12), angular(3)
    # Sclera is lightly warm, with a gentle transition near the iris and
    # perimeter. Illumination and the corneal highlight remain renderer-owned.
    tint = np.clip((r-.45)/.6, 0, 1)
    sclera = np.empty((size, size, 3), dtype=np.float32)
    for i, (mid, edge) in enumerate(zip((191, 187, 181), (168, 148, 143))):
        sclera[..., i] = mid + (edge-mid)*tint**1.5

    vessel_layer = Image.new('L', (size, size))
    draw = ImageDraw.Draw(vessel_layer)
    # Small, asymmetrical branching paths remain restricted to the sclera.
    for _ in range(46):
        a = rng.uniform(-np.pi, np.pi)
        start = rng.uniform(.63, .98)
        length = rng.uniform(.08, .30)
        steps = 18
        p = np.linspace(0, 1, steps)
        rr = start-length*p
        aa = a + rng.uniform(-.24, .24)*p + .012*np.sin(p*9+rng.uniform(0, 6))
        coords = [((.5+.5*rr[k]*np.cos(aa[k]))*size,
                   (.5+.5*rr[k]*np.sin(aa[k]))*size) for k in range(steps)]
        draw.line(coords, fill=int(rng.uniform(30, 78)), width=int(rng.integers(1, 4)))
    vessels = np.asarray(vessel_layer.filter(ImageFilter.GaussianBlur(.8)), dtype=np.float32)/255
    vessels *= np.clip((r-.455)/.06, 0, 1)
    # Warm the exposed corners progressively. Keep this transition away
    # from the iris and vary the falloff along the vascular pattern.
    corners = np.clip((np.abs(x)-.5+.012*broad)/.34, 0., 1.)
    corners = corners**2*(3-2*corners)
    sclera -= corners[..., None]*[11, 38, 32]
    sclera -= vessels[...,None]*[55, 88, 78]

    iris_r = .445 + .0035*broad + .0015*fine
    # Blend the outer boundary rather than painting a uniformly black ring.
    soft_iris = np.clip((iris_r+.012-r)/.024, 0, 1)
    radial = np.clip((r-.14)/(.445-.14), 0, 1)
    # Break up the long radial structure with curved, interleaved fibres.
    fibres = (.96 + .075*broad + .078*fine + .057*filaments
              + .064*np.sin(39*radial + broad*1.4 + fine*1.8)
              + .025*np.sin(73*radial + fine*2.3))
    # A warm inner collarette is most apparent in light and hazel eyes.
    collarette = np.exp(-((r-.205)/.048)**2) * np.clip(.68+.1*broad, .35, .95)
    # Dark radial crypts at the collarette and broken contraction furrows
    # toward the periphery. They affect iris pigment under the glossy surface.
    crypts = np.clip((fine+.32*filaments-.62)*1.2, 0, 1)
    crypts *= np.exp(-((r-.255-.014*broad)/.034)**2)
    furrows = np.exp(-((r-.367-.009*broad-.003*fine)/.005)**2)
    fibres *= 1-.26*crypts-.16*furrows
    limbus = np.clip((r-.36)/.085, 0, 1)
    iris = np.empty_like(sclera)
    for i in range(3):
        iris[...,i] = np.clip(rgb[i]*fibres*(1-.55*limbus) + collarette*(24, 10, -5)[i], 0, 255)
    color = sclera*(1-soft_iris[...,None]) + iris*soft_iris[...,None]
    pupil = np.clip((.166+.002*broad-r)/.016, 0, 1)
    color = color*(1-pupil[...,None]) + np.array([6, 7, 7])*pupil[...,None]
    # Soft upper-lid shadow is intentionally small so the material remains
    # usable in ordinary glTF viewers with their own lights.
    upper_shadow = 1 - .40*np.clip((.09-y)/.41, 0, 1)
    upper_shadow *= 1 - .26*np.clip((np.abs(x)-.48)/.37, 0, 1)
    color *= upper_shadow[...,None]
    img = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8))

    # A narrow lower wet band changes reflection only. It follows the
    # approximate visible eyelid contour and stays within the eye UV chart.
    # There is no separate tear-meniscus mesh or tracked eyelid simulation.
    lower_edge = .32*np.sqrt(np.maximum(0, 1-(x/.82)**2))
    ends = np.clip((.82-np.abs(x))/.10, 0, 1)
    wet = np.exp(-((y-(lower_edge-.012))/.014)**2)*ends
    upper_edge = -.33*np.maximum(0., 1-(x/.86)**2)
    wet += .65*np.exp(-((y-upper_edge)/.018)**2)*ends
    roughness = np.clip(.085-.067*wet, .018, .085)
    roughness_image = Image.fromarray(np.asarray(roughness*255, dtype=np.uint8))
    packed = Image.merge('RGB', (
        Image.new('L', (size, size), 255), roughness_image, Image.new('L', (size, size), 0)
    ))
    return trimesh.visual.material.PBRMaterial(
        name="human_eye_pbr",
        baseColorTexture=img,
        metallicRoughnessTexture=packed,
        metallicFactor=0.0,
        roughnessFactor=1.0,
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

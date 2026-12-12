"""Shared UV layout and native PBR maps for the clothed character."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from img_sculptor.anatomy.head import paint_face
from img_sculptor.anatomy.materials import SkinTextureSet, _skin_base_rgb

SURFACE_LAYOUT = "anatomical_atlas_v1"

# Tiles in image space, in eighths of an edge. Leave a gutter inside each tile
# so filtered samples at cuffs, seams, etc. stay in the correct material.
_TILES = {
    "face": (0, 0, 4), "shell": (4, 0, 4), "trousers": (0, 4, 4),
    "hair": (4, 4, 2), "skin": (6, 4, 2),
    "boot": (4, 6, 1), "cuff": (5, 6, 1), "sole": (6, 6, 1), "lace": (7, 6, 1),
    "metal": (6, 7, 1), "stitch": (7, 7, 1),
    "zip": (4, 7, .5), "pocket": (4.5, 7, .5), "lip": (5, 7, .5), "brow": (5.5, 7, .5),
    "crease": (4, 7.5, .5),
}
_GUTTER = .045


def atlas_uv(region, uv):
    x, y, extent = _TILES["shell" if region == "jacket" else region]
    local = np.clip(uv, 0, 1)
    if region not in ("trousers", "face"):
        # Mirror the two halves of each cylindrical chart. The front stays
        # centred, the back shares its texture, and closing edges interpolate
        # locally in both GLB and software without duplicating skin vertices.
        local[:, 0] = .5 + np.arcsin(np.sin(2*np.pi*(local[:, 0]-.5)))/np.pi
    local = _GUTTER + local * (1 - 2*_GUTTER)
    return np.array([x, 8-y-extent]) / 8 + local * (extent / 8)


def generate_clothed_textures(genome, clothing, size=512, seed=42):
    """Paint individual local UV charts without sampling the source photographs."""
    if size < 128 or size % 16:
        raise ValueError("Choose an atlas size of at least 128 pixels divisible by 16.")
    rng = np.random.default_rng(seed)
    skin = _skin_base_rgb(genome)
    coat = np.array(clothing.jacket_rgb)
    hair = np.array(clothing.hair_rgb) * .84
    # sRGB albedo, linear roughness, metal content and height variation.
    materials = {
        "face": (skin, .49, 0, .08),
        "skin": (skin, .52, 0, .07),
        "brow": (hair*.83, .62, 0, .06),
        "lip": (skin*[.88, .63, .66], .42, 0, .05),
        "crease": (skin*[.35, .16, .17], .82, 0, 0),
        "hair": (hair, .46, 0, .16),
        "shell": (coat, .73, 0, .16),
        "pocket": (coat*.65, .79, 0, .13),
        "zip": (coat*.39, .64, 0, .15),
        "stitch": (coat*.81, .82, 0, .08),
        "cuff": (coat*.92, .76, 0, .12),
        "trousers": (clothing.trouser_rgb, .82, 0, .18),
        "boot": (clothing.boot_rgb, .54, 0, .13),
        "sole": ((33, 30, 28), .78, 0, .12),
        "lace": ((113, 100, 84), .77, 0, .18),
        "metal": ((135, 131, 119), .34, .85, .02),
    }
    albedo = np.zeros((size, size, 3), dtype=np.uint8)
    normal = np.empty_like(albedo)
    normal[:] = (128, 128, 255)
    roughness = np.full((size, size), 180, dtype=np.uint8)
    metallic = np.zeros_like(roughness)
    thickness = np.zeros_like(roughness)
    for name, (base, rough, metal, strength) in materials.items():
        x, y, width = (int(k*size/8) for k in _TILES[name])
        tile = np.s_[y:y+width, x:x+width]
        if name == "face":
            pad = round(_GUTTER*width)
            maps = paint_face(genome, width-2*pad, seed)
            for target, key in ((albedo, "albedo"), (normal, "normal"), (roughness, "roughness")):
                target[tile] = np.pad(maps[key], [(pad, pad)]*2 + [(0, 0)]*(target.ndim-2), mode="edge")
        else:
            fine = rng.standard_normal((width, width), dtype=np.float32)
            broad = gaussian_filter(fine, max(1, width/48), mode="wrap")
            broad /= max(1e-6, broad.std())
            relief = fine*.5
            pigment = 1.85*broad+2.1*fine
            row, col = np.indices(fine.shape, dtype=np.float32)
            if name in ("shell", "trousers", "cuff"):
                twill = np.sin(1.68*col+.9*row) * np.cos(1.48*row-.22*col)
                relief += twill
                pigment += 4*twill
            elif name == "hair":
                # Gently curved, uneven fiber groups on the swept scalp UVs.
                # The lower contrast keeps coarse mip levels from reading as
                # uniformly spaced black grooves across the whole head.
                phase = col + .016*width*np.sin(row*4.2/width+col*5.3/width)
                fibers = (np.sin(phase*1.66 + .2*np.sin(row/17))
                          + .42*np.sin(phase*.87+row/37)
                          + .26*np.sin(phase*.41-row/79))
                pigment += (4.6+1.1*np.sin(phase*.045))*fibers + 1.8*np.sin(phase*.19)
                relief += .38*fibers
            color = np.asarray(base)+pigment[..., None]
            if name == "brow":
                # Fine lash tips transmit more of the surrounding lid color.
                tint = .48*np.clip(1-row/width, 0, 1)**1.5
                color = color*(1-tint[..., None]) + skin*tint[..., None]
            if name == "hair":
                # The first UV row lies at the hairline and at the bases of
                # the swept locks. A narrow mottled transition lets some
                # scalp color show through the dense root area.
                roots = np.clip((row/width-.875)/.077, 0, 1)**1.8
                roots *= np.clip(.86 + .11*broad, .48, .96)
                roots *= np.clip(.78 + .32*np.sin(phase*.93)
                                 + .21*np.sin(phase*.37 + row*.012), 0, 1)
                color = color*(1-roots[..., None]) + skin*roots[..., None]
            albedo[tile] = np.clip(color, 0, 255)
            dy, dx = np.gradient(relief * strength)
            xyz = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
            xyz /= np.linalg.norm(xyz, axis=-1, keepdims=True)
            normal[tile] = np.clip(127.5*(xyz+1), 0, 255)
            roughness[tile] = np.clip((rough+.025*fine+.014*broad)*255, 10, 249)
            metallic[tile] = round(metal*255)
        if name in ("skin", "lip", "face"):
            thickness[tile] = round((.44+.35*genome.subsurface_scattering)*255)
    return SkinTextureSet(*(Image.fromarray(arr) for arr in
                            (albedo, normal, roughness, thickness, metallic)))

"""Dedicated face maps and UVs for the closed hm08 head surface."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

import numpy as np
from PIL import Image
import trimesh

from img_sculptor.anatomy.atlas import _GUTTER
from img_sculptor.anatomy.face_maps import generate_face_maps
from img_sculptor.anatomy.head import _template
from img_sculptor.core.schemas import AnatomyGenome, QualityProfile

PIGMENTS = {
    "adult_a": "young_caucasian_female",
    "adult_b": "young_caucasian_male",
    "mature": "middleage_caucasian_female",
}


def select_pigment(genome: AnatomyGenome) -> str:
    if genome.skin_template != "auto":
        return genome.skin_template
    if genome.age_years >= 45:
        return "mature"
    return "adult_b" if genome.biological_dimorphism > .65 else "adult_a"


def face_size(genome: AnatomyGenome, profile: QualityProfile) -> int:
    if genome.face_resolution:
        return genome.face_resolution
    if profile in (QualityProfile.ULTRA, QualityProfile.PRODUCTION):
        return 4096
    if profile == QualityProfile.HIGH:
        return 2048
    if genome.skin_template != "auto" or genome.skin_seed != 42:
        return 1024
    return 0


@dataclass
class FaceSurface:
    maps: dict[str, Image.Image]
    template: str
    triangles: np.ndarray
    uv: np.ndarray
    material: trimesh.visual.material.PBRMaterial

    def preview_meshes(self, skin):
        """Use the same two triangle sets and UVs as the GLB primitives."""
        def part(mask, material):
            ids, faces = np.unique(skin.faces[mask], return_inverse=True)
            return trimesh.Trimesh(
                vertices=skin.vertices[ids], faces=faces.reshape(-1, 3),
                vertex_normals=skin.vertex_normals[ids], process=False,
                visual=trimesh.visual.TextureVisuals(uv=self.uv[ids], material=material),
            )

        body = part(~self.triangles, skin.visual.material)
        body.metadata.update(surface_layout=skin.metadata["surface_layout"],
                             subsurface_scattering=skin.metadata["subsurface_scattering"])
        face = part(self.triangles, self.material)
        face.metadata["face_material"] = True
        return body, face


def build_face_surface(skin, genome: AnatomyGenome, size: int, atlas) -> FaceSurface:
    """Give the head its own local coordinates without changing the vertex order."""
    first, end = skin.metadata["face_range"]
    in_face = (skin.faces >= first) & (skin.faces < end)
    triangles = in_face.all(axis=1)
    if not np.any(triangles) or np.any(in_face.any(axis=1) != triangles):
        raise ValueError("Head triangles must form a separate closed component.")
    uv = np.asarray(skin.visual.uv).copy()
    uv[first:end] = (uv[first:end]*2 - [0., 1.] - _GUTTER) / (1 - 2*_GUTTER)
    if not np.all((uv >= 0) & (uv <= 1)):
        raise ValueError("Face UVs fall outside the local chart.")

    template = select_pigment(genome)
    pigment = _template()["pigment"]
    if template != "adult_a":
        with files("img_sculptor").joinpath("resources/pigments.npz").open("rb") as stream:
            with np.load(stream, allow_pickle=False) as data:
                pigment = data[template]
    maps = generate_face_maps(genome, size, genome.skin_seed, template, pigment_source=pigment)
    # The OBJ and original atlas stay usable as a lower-resolution fallback.
    width = atlas.albedo.width // 2
    pad = round(width * _GUTTER)
    edge = width - 2 * pad
    for key in ("albedo", "normal", "roughness"):
        tile = np.asarray(maps[key].resize((edge, edge), Image.Resampling.LANCZOS))
        tile = np.pad(tile, [(pad, pad)]*2 + [(0, 0)]*(tile.ndim-2), mode="edge")
        getattr(atlas, key).paste(Image.fromarray(tile), (0, 0))
    packed = Image.merge("RGB", (Image.new("L", (size, size), 255),
                                 maps["roughness"], Image.new("L", (size, size), 0)))
    material = trimesh.visual.material.PBRMaterial(
        name="facial_skin", baseColorTexture=maps["albedo"], normalTexture=maps["normal"],
        metallicRoughnessTexture=packed, roughnessFactor=1., metallicFactor=0.,
    )
    return FaceSurface(maps, template, triangles, uv, material)

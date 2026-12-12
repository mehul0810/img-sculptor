"""Autonomous 4-view consistent reference image synthesizer for the no-image path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from img_sculptor.anatomy.clothed_fitter import (
    ClothingSpec,
    build_clothed_human_mesh,
    generate_clothed_textures,
    parse_clothing_spec,
)
from img_sculptor.anatomy.materials import create_eye_material, create_skin_material
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.renderer import _render_mesh_view


@dataclass(frozen=True)
class GeneratedReferenceSet:
    views: Dict[str, Path]
    clothing: ClothingSpec
    generator_backend: str


def generate_multiview_references(
    prompt: str,
    genome: AnatomyGenome,
    output_dir: Path,
    resolution: tuple[int, int] = (256, 320),
) -> GeneratedReferenceSet:
    """Synthesize geometrically consistent front/side/back/three_quarter references from prompt."""
    ref_dir = output_dir / "generated_references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    clothing = parse_clothing_spec(prompt)
    lm = compute_landmarks(genome)
    ref_mesh, eyes = build_clothed_human_mesh(lm, genome, clothing, radial_segments=32)
    tex = generate_clothed_textures(genome, clothing, size=512)

    eyes.visual.material = create_eye_material(genome)
    ref_mesh.visual.material = create_skin_material(genome, tex)
    view_yaws = {
        "front": 0.0,
        "side": 90.0,
        "back": 180.0,
        "three_quarter": 35.0,
    }
    views: Dict[str, Path] = {}
    for name, yaw in view_yaws.items():
        img = _render_mesh_view(
            ref_mesh,
            base_rgb=(175.0, 145.0, 128.0),
            yaw_deg=yaw,
            resolution=resolution,
            albedo_img=tex.albedo,
            eyes_mesh=eyes,
        )
        out_p = ref_dir / f"{name}.png"
        img.save(out_p)
        views[name] = out_p

    return GeneratedReferenceSet(
        views=views,
        clothing=clothing,
        generator_backend="deterministic_multiview_anatomical_synthesizer",
    )

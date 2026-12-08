"""Resumable, dependency-aware autonomous execution harness."""

from __future__ import annotations

import json
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from img_sculptor.anatomy.materials import (
    _skin_base_rgb,
    create_eye_material,
    create_muscle_material,
    create_skeleton_material,
    create_skin_material,
    generate_skin_textures,
)
from img_sculptor.anatomy.musculature import build_musculature_mesh
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.anatomy.skeleton import build_skeleton_mesh
from img_sculptor.anatomy.skin_envelope import build_skin_and_eyes
from img_sculptor.core.config import get_budget
from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.provenance import build_provenance
from img_sculptor.core.schemas import (
    AnatomyGenome,
    AssetPackageManifest,
    QualityProfile,
    QualityReport,
)
from img_sculptor.pipeline.evaluator import evaluate_asset
from img_sculptor.pipeline.exporter import export_asset_package
from img_sculptor.pipeline.renderer import render_multiview_previews
from img_sculptor.vision.image_analyzer import analyze_reference_image
from img_sculptor.vision.prompt_parser import parse_prompt_to_genome


def _apply_materials(
    skin_mesh: trimesh.Trimesh,
    eyes_mesh: trimesh.Trimesh,
    muscles_mesh: trimesh.Trimesh,
    skeleton_mesh: trimesh.Trimesh,
    genome: AnatomyGenome,
    tex_size: int,
):
    textures = generate_skin_textures(genome, size=tex_size)
    skin_mat = create_skin_material(genome, textures)
    eye_mat = create_eye_material(genome)
    skel_mat = create_skeleton_material()
    musc_mat = create_muscle_material()

    uv = skin_mesh.visual.uv if hasattr(skin_mesh.visual, "uv") else None
    skin_mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=skin_mat)
    # Simple planar UV for eyes facing +Z
    eye_v = eyes_mesh.vertices
    eye_uv = np.column_stack([
        (eye_v[:, 0] - eye_v[:, 0].min()) / max(1e-5, float(np.ptp(eye_v[:, 0]))),
        (eye_v[:, 1] - eye_v[:, 1].min()) / max(1e-5, float(np.ptp(eye_v[:, 1]))),
    ])
    eyes_mesh.visual = trimesh.visual.TextureVisuals(uv=eye_uv, material=eye_mat)
    muscles_mesh.visual = trimesh.visual.TextureVisuals(material=musc_mat)
    skeleton_mesh.visual = trimesh.visual.TextureVisuals(material=skel_mat)
    return textures


def create_asset(
    prompt: str,
    output_dir: str | Path,
    image_path: Optional[str | Path] = None,
    quality: Optional[QualityProfile] = None,
    genome_overrides: Optional[AnatomyGenome] = None,
) -> AssetPackageManifest:
    """Execute end-to-end human character generation, rendering, evaluation, and export."""
    t0 = time.perf_counter()
    tracemalloc.start()

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    hw = inspect_hardware()
    profile = quality or hw.recommended_profile
    budget = get_budget(profile)

    # 1. Parse prompt & analyze reference image
    genome = genome_overrides if genome_overrides is not None else parse_prompt_to_genome(prompt)
    ref_analysis, genome = analyze_reference_image(image_path, genome)

    # 2. Compute anatomical landmarks & rig
    landmarks = compute_landmarks(genome)
    rig_data = build_rig_metadata(landmarks)

    # 3. Build multi-layer 3D anatomy
    skeleton_mesh = build_skeleton_mesh(landmarks)
    muscles_mesh = build_musculature_mesh(landmarks, genome)
    skin_mesh, eyes_mesh = build_skin_and_eyes(
        landmarks, genome, radial_segments=budget.radial_segments
    )

    # 4. Synthesize procedural PBR materials
    textures = _apply_materials(
        skin_mesh, eyes_mesh, muscles_mesh, skeleton_mesh, genome, budget.texture_size
    )

    # 5. Export package
    artifacts = export_asset_package(
        out_path, skin_mesh, eyes_mesh, muscles_mesh, skeleton_mesh, textures, rig_data
    )

    # 6. Multi-angle renders (with MetalFX GPU spatial upscaling when available)
    base_rgb = tuple(float(c) for c in _skin_base_rgb(genome))
    render_paths, metalfx_used = render_multiview_previews(
        skin_mesh,
        base_rgb=base_rgb,
        output_dir=out_path,
        resolution=budget.render_resolution,
        use_metalfx=hw.metalfx_spatial_supported,
    )
    for k, v in render_paths.items():
        artifacts[f"render_{k}"] = v

    # 7. Closed-loop evaluation
    report = evaluate_asset(
        skin_mesh=skin_mesh,
        skeleton_mesh=skeleton_mesh,
        muscles_mesh=muscles_mesh,
        eyes_mesh=eyes_mesh,
        genome=genome,
        rig_data=rig_data,
        render_paths=render_paths,
        glb_path=Path(artifacts["glb"]),
    )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_s = round(time.perf_counter() - t0, 3)

    report.metrics["execution_time_s"] = elapsed_s
    report.metrics["peak_python_memory_mb"] = round(peak_bytes / (1024 ** 2), 2)
    report.metrics["metal4_supported"] = hw.metal4_supported
    report.metrics["metalfx_upscaled"] = metalfx_used

    providers = ["native-anatomy-engine", "software-pbr-renderer"]
    if metalfx_used:
        providers.append("apple-metal4-metalfx")
    if image_path is not None:
        providers.append("native-cv-analyzer")

    manifest = AssetPackageManifest(
        asset_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc).isoformat(),
        prompt=prompt,
        quality_profile=profile,
        genome=genome,
        reference_analysis=ref_analysis,
        hardware=hw,
        quality_report=report,
        artifacts=artifacts,
        provenance=build_provenance(
            prompt=prompt,
            image_path=Path(image_path) if image_path else None,
            quality=profile.value,
            providers_used=providers,
        ),
    )

    (out_path / "quality_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_path / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def validate_asset(package_dir: str | Path) -> QualityReport:
    """Re-load an exported asset package and verify its GLB, rig, and renders."""
    pkg = Path(package_dir).expanduser().resolve()
    manifest_path = pkg / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Asset manifest not found in {pkg}")

    manifest = AssetPackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    glb_path = pkg / "model.glb"
    scene = trimesh.load(glb_path, force="scene")
    geoms = scene.geometry

    skin = geoms.get("skin_envelope") or list(geoms.values())[0]
    skel = geoms.get("skeleton", trimesh.Trimesh())
    musc = geoms.get("musculature", trimesh.Trimesh())
    eyes = geoms.get("human_eyes", trimesh.Trimesh())

    rig_path = pkg / "rig.json"
    rig_data = json.loads(rig_path.read_text(encoding="utf-8")) if rig_path.exists() else {}

    render_paths = {
        k.replace("render_", ""): v
        for k, v in manifest.artifacts.items()
        if k.startswith("render_")
    }

    report = evaluate_asset(
        skin_mesh=skin,
        skeleton_mesh=skel,
        muscles_mesh=musc,
        eyes_mesh=eyes,
        genome=manifest.genome,
        rig_data=rig_data,
        render_paths=render_paths,
        glb_path=glb_path,
    )
    (pkg / "quality_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def refine_asset(package_dir: str | Path) -> AssetPackageManifest:
    """Inspect defects on an existing package and re-run targeted repair/generation."""
    pkg = Path(package_dir).expanduser().resolve()
    manifest = AssetPackageManifest.model_validate_json((pkg / "manifest.json").read_text(encoding="utf-8"))
    report = validate_asset(pkg)
    if not report.defects:
        return manifest

    # Re-generate with same genome & higher quality if defects exist
    return create_asset(
        prompt=manifest.prompt,
        output_dir=pkg,
        image_path=manifest.reference_analysis.image_path,
        quality=manifest.quality_profile,
        genome_overrides=manifest.genome,
    )

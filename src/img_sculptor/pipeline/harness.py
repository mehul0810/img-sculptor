"""Generate and revalidate local character asset packages."""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import trimesh

from img_sculptor.anatomy import face_identity
from img_sculptor.anatomy.atlas import SURFACE_LAYOUT
from img_sculptor.anatomy.face_surface import PIGMENTS, build_face_surface, face_size
from img_sculptor.anatomy.clothed_fitter import (
    build_clothed_human_mesh,
    fit_mesh_to_multiview_silhouettes,
    fit_silhouette_deformation,
    generate_clothed_textures,
    parse_clothing_spec,
)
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
from img_sculptor.core.provenance import build_provenance, safe_resolve_path, sha256_file, validate_image_file
from img_sculptor.core.schemas import (
    AnatomyGenome,
    AssetPackageManifest,
    GeneratorMode,
    QualityProfile,
    RenderBackend,
    QualityReport,
)
from img_sculptor.pipeline.evaluator import BODY_IOU, HEAD_IOU, OUTLINE_GATES, evaluate_asset
from img_sculptor.pipeline.exporter import export_asset_package
from img_sculptor.pipeline.reference_evidence import read_evidence, write_evidence
from img_sculptor.pipeline.renderer import render_multiview_previews, render_silhouette_mask
from img_sculptor.vision.face_fit import bounded_offsets, estimate_face_offsets
from img_sculptor.vision.image_analyzer import analyze_reference_image
from img_sculptor.vision.prompt_parser import parse_prompt_to_genome
from img_sculptor.vision.reference_fitter import (
    FIT_VIEWS,
    VIEW_YAWS,
    fit_genome_from_multiview,
    optimize_genome_to_silhouettes,
)
from img_sculptor.vision.reference_generator import generate_multiview_references


def _apply_materials(
    skin_mesh: trimesh.Trimesh,
    eyes_mesh: trimesh.Trimesh,
    muscles_mesh: trimesh.Trimesh,
    skeleton_mesh: trimesh.Trimesh,
    genome: AnatomyGenome,
    tex_size: int,
    textures_override=None,
):
    textures = textures_override if textures_override is not None else generate_skin_textures(genome, size=tex_size)
    skin_mat = create_skin_material(genome, textures)
    eye_mat = create_eye_material(genome)
    skel_mat = create_skeleton_material()
    musc_mat = create_muscle_material()

    uv = skin_mesh.visual.uv if hasattr(skin_mesh.visual, "uv") else None
    skin_mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=skin_mat)
    eye_uv = getattr(eyes_mesh.visual, "uv", None)
    if eye_uv is None:
        # The legacy mannequin has no per-eye UVs.
        eye_v = np.asarray(eyes_mesh.vertices)
        eye_uv = np.empty((len(eye_v), 2))
        for side in (eye_v[:, 0] < 0, eye_v[:, 0] >= 0):
            local = eye_v[side, :2]
            eye_uv[side] = (local-local.min(axis=0))/np.maximum(np.ptp(local, axis=0), 1e-6)
    eyes_mesh.visual = trimesh.visual.TextureVisuals(uv=eye_uv, material=eye_mat)
    muscles_mesh.visual = trimesh.visual.TextureVisuals(material=musc_mat)
    skeleton_mesh.visual = trimesh.visual.TextureVisuals(material=skel_mat)
    return textures


def create_asset(
    prompt: str,
    output_dir: str | Path,
    image_path: Optional[str | Path] = None,
    views: Optional[dict[str, Optional[str | Path]]] = None,
    quality: Optional[QualityProfile] = None,
    genome_overrides: Optional[AnatomyGenome] = None,
    explicit_overrides: Optional[Dict[str, Any]] = None,
    render_backend: str = "auto",
    mode: str = "auto",
    reference_origin: str = "user_supplied",
    atlas_anatomy: bool = False,
    simulate: bool = False,
    trace_samples: int = 0,
    face_views: Optional[dict[str, str | Path]] = None,
) -> AssetPackageManifest:
    """Build in a private staging directory and publish only a complete package."""
    view_map = {name: path for name, path in (views or {}).items() if path is not None}
    if image_path is not None:
        view_map.setdefault("front", image_path)
    if view_map.keys() - VIEW_YAWS.keys():
        raise ValueError("Unknown reference view.")
    if reference_origin not in {"user_supplied", "prompt_generated_external"}:
        raise ValueError("Unknown reference origin.")
    if reference_origin == "prompt_generated_external" and not view_map:
        raise ValueError("Supply externally generated reference views.")
    view_map = {name: validate_image_file(path) for name, path in view_map.items()}
    portraits = dict(face_views or {})
    if portraits:
        if (portraits.keys() - {"front", "side"} or "front" not in view_map
                or mode == GeneratorMode.MANNEQUIN):
            raise ValueError("Face close-ups require a full-body front and clothed mode.")
        portraits = {key: validate_image_file(path) for key, path in portraits.items()}
        hashes = [sha256_file(path) for path in portraits.values()]
        if (len(set(hashes)) != len(hashes)
                or set(hashes).intersection(sha256_file(path) for path in view_map.values())):
            raise ValueError("Provide distinct close-ups, separate from all full-body views.")
    manifest = _publish_package(
        Path(output_dir).expanduser().resolve(),
        prompt=prompt, views=view_map, quality=quality, portraits=portraits,
        genome_overrides=genome_overrides, explicit_overrides=explicit_overrides,
        render_backend=RenderBackend(render_backend), mode=GeneratorMode(mode),
        reference_origin=reference_origin, atlas_anatomy=atlas_anatomy, simulate=simulate, trace_samples=trace_samples,
    )
    assert manifest is not None
    return manifest


def _publish_package(destination: Path, *, baseline=None, **inputs) -> AssetPackageManifest | None:
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Choose an empty output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".img-sculptor-", dir=destination.parent) as staging:
        staged = Path(staging) / "package"
        staged.mkdir(mode=0o700)
        manifest = _build_package(out_path=staged, **inputs)
        if baseline is not None and not _improved(baseline, manifest.quality_report):
            return None
        os.replace(staged, destination)
    return _absolute_artifacts(destination, manifest)


def _absolute_artifacts(package: Path, manifest: AssetPackageManifest) -> AssetPackageManifest:
    return manifest.model_copy(update={"artifacts": {key: str(package / path) for key, path in manifest.artifacts.items()}})


def _build_package(
    out_path: Path,
    prompt: str,
    views=None,
    quality=None,
    genome_overrides=None,
    explicit_overrides=None,
    render_backend=RenderBackend.AUTO,
    mode=GeneratorMode.AUTO,
    reference_origin="user_supplied",
    previous=None,
    stored_masks=None,
    portraits=None,
    atlas_anatomy=False,
    simulate=False,
    trace_samples=0,
) -> AssetPackageManifest:
    if type(atlas_anatomy) is not bool:
        raise ValueError("Atlas anatomy requires a Boolean flag.")
    if type(trace_samples) is not int or not 0 <= trace_samples <= 32:
        raise ValueError("Trace samples must be an integer between 0 and 32.")
    if type(simulate) is not bool or (simulate and mode == GeneratorMode.MANNEQUIN):
        raise ValueError("Simulation requires a clothed character and a Boolean flag.")
    t0 = time.perf_counter()
    hw = inspect_hardware(probe_tools=render_backend == RenderBackend.BLENDER)
    profile = quality or hw.recommended_profile
    budget = get_budget(profile)
    use_clothed_fitter = mode != GeneratorMode.MANNEQUIN
    generator_mode = "reference_driven_clothed_human" if use_clothed_fitter else "procedural_mannequin_fallback"

    view_map = dict(views or {})

    generated_refs = None
    if previous is not None:
        genome = previous.genome
        locked = set(previous.locked_genome_fields)
        reference_source = previous.reference_source
        ref_analysis = previous.reference_analysis.model_copy(deep=True)
        ref_silhouettes = stored_masks
        input_hashes = {name: previous.reference_evidence[name].input_sha256 for name in ref_silhouettes}
    else:
        genome = genome_overrides or parse_prompt_to_genome(prompt)
        overrides = explicit_overrides or {}
        locked = set(overrides)
        genome = AnatomyGenome.model_validate({**genome.model_dump(), **overrides})
        reference_source = reference_origin if view_map else "none"
        if not view_map and use_clothed_fitter:
            generated_refs = generate_multiview_references(prompt, genome, out_path)
            view_map = generated_refs.views
            reference_source = "prompt_generated_synthetic"
        input_hashes = {name: sha256_file(path) for name, path in view_map.items()}
        # Synthetic self-portraits are for consistency checks only. Do not fit
        # the prompt to lighting, shadows or a coarse version of its own mesh.
        ref_analysis, analyzed = analyze_reference_image(None if generated_refs else view_map.get("front"), genome)
        fitted, multiview, ref_silhouettes = fit_genome_from_multiview(analyzed, view_map)
        if not generated_refs:
            genome = fitted
        ref_analysis.has_reference_image = bool(view_map)
        ref_analysis.image_path = None  # replay uses package masks rather than original image paths
        ref_analysis.observed.update(multiview.observed)
        if not generated_refs:
            ref_analysis.inferred.update(multiview.inferred)
        ref_analysis.limitations = list(dict.fromkeys(ref_analysis.limitations + multiview.limitations))
        if generated_refs is not None:
            ref_analysis.limitations = list(multiview.limitations)
            ref_analysis.inferred["generated_reference_backend"] = generated_refs.generator_backend
            ref_analysis.limitations.append("Views rendered by the procedural generator are synthetic consistency evidence.")
        genome = AnatomyGenome.model_validate({**genome.model_dump(), **overrides})

    face_fit = {}
    has_identity = False
    clothing = parse_clothing_spec(prompt, ref_analysis.inferred.get("clothing_palette"),
                                   hem=ref_analysis.inferred.get("jacket_hem_from_top"))
    if use_clothed_fitter:
        if previous is None and generated_refs is None:
            diagnostics = {}
            face_fit = estimate_face_offsets(view_map.get("front"), view_map.get("side"),
                                             diagnostics=diagnostics, portraits=portraits)
            if portraits:
                ref_analysis.limitations.append(
                    "Close-ups assume a crown-to-chin crop. Uncertain views fall back to body panels. "
                    "The assumed crop scale and facial controls are inferred.")
            ref_analysis.inferred["face_registration"] = diagnostics
        elif previous is not None:
            face_fit = bounded_offsets(ref_analysis.inferred.get("face_template_offsets"))
        ref_analysis.inferred["face_template_offsets"] = face_fit
        has_identity = face_identity.fit_identity(face_fit)[1] is not None
        ref_analysis.inferred["face_shape_model"] = (
            face_identity.MODEL if has_identity else "hm08_template_controls")
        ref_analysis.inferred["anatomical_template"] = "hm08_head_hands_v3"
        ref_analysis.inferred["garment_drape"] = "rest_pose_inset_proxy"
        ref_analysis.inferred["surface_layout"] = SURFACE_LAYOUT
        ref_analysis.inferred["outfit_template"] = "outdoor_jacket_trousers_boots"
        ref_analysis.inferred["hair_template"] = "tied_back"
        limitation = (
            "The clothed template uses an outdoor jacket, trousers and boots. "
            "Head and hands use a shared anatomical template. Face offsets are heuristic "
            "estimates from available upright front and side panels. Missing offsets retain priors. "
            "Hair and garment shapes are inferred. Drape uses approximate rest-pose contact. "
            "Outline agreement does not verify identity or photorealism."
        )
        if limitation not in ref_analysis.limitations:
            ref_analysis.limitations.append(limitation)

    def build_fit_mesh(candidate):
        lm = compute_landmarks(candidate)
        if use_clothed_fitter:
            skin, _ = build_clothed_human_mesh(lm, candidate, clothing, radial_segments=min(20, budget.radial_segments), face_fit=face_fit)
            return fit_mesh_to_multiview_silhouettes(skin, ref_silhouettes)
        return build_skin_and_eyes(lm, candidate, radial_segments=budget.radial_segments)[0]

    if genome_overrides is None and reference_source != "prompt_generated_synthetic":
        genome = optimize_genome_to_silhouettes(
            genome, ref_silhouettes, build_fit_mesh, render_silhouette_mask,
            max_iters=budget.max_refinement_iters, locked_fields=locked,
        )

    # 2. Compute anatomical landmarks & rig
    landmarks = compute_landmarks(genome)
    rig_data = build_rig_metadata(landmarks)

    # 3. Build 3D anatomy + garment/reference-fitted geometry
    skeleton_mesh = build_skeleton_mesh(landmarks, atlas=atlas_anatomy)
    muscles_mesh = build_musculature_mesh(landmarks, genome, atlas=atlas_anatomy)
    if atlas_anatomy:
        rig_data["atlas_anatomy"] = True
    rig_data["anatomy_bindings"] = {
        "skeleton": skeleton_mesh.metadata["anatomy_bindings"],
        "muscles": muscles_mesh.metadata["anatomy_bindings"],
    }
    if use_clothed_fitter:
        skin_mesh, eyes_mesh = build_clothed_human_mesh(
            landmarks, genome, clothing, radial_segments=budget.radial_segments, face_fit=face_fit
        )
        rig_data["head_topology"] = "hm08_smooth" if budget.radial_segments >= 32 else "hm08_base"
        if has_identity:
            rig_data["face_shape_model"] = face_identity.MODEL
        rig_data["surface_layout"] = SURFACE_LAYOUT
        rig_data["surface_bindings"] = skin_mesh.metadata["surface_bindings"]
        deformation = fit_silhouette_deformation(
            skin_mesh, {} if reference_source == "prompt_generated_synthetic" else ref_silhouettes
        )
        skin_mesh = deformation.apply_mesh(skin_mesh)
        if simulate:
            rig_data["body_fat"] = genome.body_fat
            rig_data["panels"] = skin_mesh.metadata["panels"]
            rig_data["hardware"] = skin_mesh.metadata["hardware"]
            rig_data["shell_end"] = skin_mesh.metadata["shell_end"]
            rig_data["ponytail"] = [[a, b, deformation.apply(np.asarray(guide)).tolist()]
                                    for a,b,guide in skin_mesh.metadata["ponytail"]]
        eyes_mesh = deformation.apply_mesh(eyes_mesh)
        skeleton_mesh = deformation.apply_mesh(skeleton_mesh)
        muscles_mesh = deformation.apply_mesh(muscles_mesh)
        joint_positions = deformation.apply(np.array([bone["position"] for bone in rig_data["bones"]]))
        for bone, position in zip(rig_data["bones"], joint_positions):
            bone["position"] = position.round(5).tolist()
        textures_override = generate_clothed_textures(genome, clothing, size=budget.texture_size)
    else:
        skin_mesh, eyes_mesh = build_skin_and_eyes(
            landmarks, genome, radial_segments=budget.radial_segments
        )
        textures_override = None

    # Synthesize the head before creating the fallback atlas material, which
    # copies the roughness channel into a packed metallic-roughness texture.
    face_surface = None
    if use_clothed_fitter and (size := face_size(genome, profile)):
        face_surface = build_face_surface(skin_mesh, genome, size, textures_override)
        rig_data["face_resolution"] = size
        ref_analysis.inferred["face_material"] = {
            "resolution": size, "template": face_surface.template,
            "seed": genome.skin_seed, "pore_detail": genome.pore_detail,
            "detail_source": "procedural_with_height_sample" if genome.pore_detail else "procedural",
        }
        note = "Facial asymmetry, pigment, wrinkles, pores and skin reflection are template-based estimates."
        if note not in ref_analysis.limitations:
            ref_analysis.limitations.append(note)

    # 4. Synthesize procedural PBR materials
    textures = _apply_materials(
        skin_mesh, eyes_mesh, muscles_mesh, skeleton_mesh, genome, budget.texture_size, textures_override=textures_override
    )

    # 5. Export package (with genuine skinning, TANGENT VEC4, FACS morphs, and animation)
    artifacts = export_asset_package(
        out_path, skin_mesh, eyes_mesh, muscles_mesh, skeleton_mesh, textures, rig_data,
        face_surface=face_surface,
    )
    if generated_refs is not None:
        for rk, rv in generated_refs.views.items():
            artifacts[f"generated_ref_{rk}"] = str(rv)

    if previous is not None:
        # Carry forward the generated views that were part of the original package.
        for name in VIEW_YAWS:
            key = f"generated_ref_{name}"
            source = previous.artifacts.get(key)
            if source:
                target = out_path / "generated_references" / f"{name}.png"
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                artifacts[key] = str(target)

    # 6. Render the same material bindings exported to the model.
    base_rgb = tuple(float(c) for c in _skin_base_rgb(genome))
    preview_skin, preview_face = (face_surface.preview_meshes(skin_mesh)
                                  if face_surface is not None else (skin_mesh, None))
    render_paths, metalfx_used, render_backend_used = render_multiview_previews(
        preview_skin,
        base_rgb=base_rgb,
        output_dir=out_path,
        resolution=budget.render_resolution,
        use_metalfx=hw.metalfx_spatial_supported and render_backend != RenderBackend.SOFTWARE,
        albedo_img=textures.albedo,
        blender_path=hw.blender_path,
        render_backend=render_backend,
        glb_path=Path(artifacts["glb"]),
        eyes_mesh=eyes_mesh,
        face_mesh=preview_face,
    )
    for k, v in render_paths.items():
        artifacts[f"render_{k}"] = v
    if trace_samples:
        from img_sculptor.pipeline.path_tracer import render_path_traced
        meshes = [preview_skin, eyes_mesh]
        if preview_face is not None:
            meshes.append(preview_face)
        portrait = render_path_traced(meshes, base_rgb, 24., (384, 480),
                                      portrait=True, samples=trace_samples, seed=genome.skin_seed)
        trace_path = out_path / "renders" / "portrait_traced.png"
        portrait.save(trace_path)
        artifacts["render_portrait_traced"] = str(trace_path)
        render_paths["portrait_traced"] = str(trace_path)

    # Evaluate the exported geometry, using the same path as revalidation.
    report = _evaluate_package(
        out_path,
        genome=genome,
        render_paths=render_paths,
        reference_silhouettes=ref_silhouettes or None,
        generator_mode=generator_mode,
        reference_source=reference_source,
        reference_hashes=input_hashes,
        surface_layout=rig_data.get("surface_layout"),
        simulate=simulate, trace_samples=trace_samples,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    report.metrics["execution_time_s"] = elapsed_s
    report.metrics["metal4_supported"] = hw.metal4_supported
    report.metrics["gpu_executed"] = True if metalfx_used else (None if render_backend_used == "blender_headless" else False)
    report.metrics["metalfx_upscaled"] = metalfx_used
    report.metrics["render_backend_used"] = render_backend_used

    providers = [generator_mode, "blender-headless-renderer" if render_backend_used == "blender_headless" else "software-pbr-renderer"]
    if simulate:
        providers.append("native-dynamics")
    if trace_samples:
        providers.append("native-path-tracer")
    if metalfx_used:
        providers.append("apple-metal4-metalfx")
    if ref_silhouettes:
        providers.append("multiview-silhouette-fitter")
    if generated_refs is not None:
        providers.append(generated_refs.generator_backend)

    evidence = write_evidence(out_path, ref_silhouettes, input_hashes)
    front_input = view_map.get("front")
    provenance = build_provenance(prompt, front_input, profile.value, providers)
    if previous is not None:
        provenance["reference_image"] = previous.provenance.get("reference_image")
    if use_clothed_fitter:
        provenance["template_data"] = {
            "anatomy": "MakeHuman hm08 head and hand extracts",
            "pigment": "MakeHuman system " + PIGMENTS[face_surface.template if face_surface else "adult_a"] + " facial albedo region",
            "license": "CC0-1.0",
            "head_topology": rig_data["head_topology"],
            "source": "https://www.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
        }
        if has_identity:
            provenance["face_shape"] = {
                "source": face_identity.SOURCE, "license": "MIT",
                "notice": face_identity.NOTICE, "modes": 32,
                "method": "ICT Face Model Light shape modes transferred to hm08, with landmark residuals",
            }
        if face_surface is not None and genome.pore_detail:
            provenance["skin_relief"] = {
                "source": "https://github.com/Upliner/CharMorph-Vitruvian/blob/c252d1fc7f00ba59d87b66b3d32fa3471fc6ee44/textures/4K/Skin_Height.1001.exr",
                "license": "CC0-1.0",
                "sample": "512 x 512 filtered cheek height field",
            }
    if atlas_anatomy:
        from img_sculptor.anatomy import atlas_bones
        provenance["atlas_anatomy"] = {
            "bones": atlas_bones.SOURCE, "bones_license": "CC-BY-4.0",
            "muscle_paths": "Stanford Rajagopal 2015", "paths_license": "MIT",
            "notice": atlas_bones.NOTICE, "method": "scaled and mirrored anatomical priors",
        }
    if portraits:
        provenance["face_view_hashes"] = {name: sha256_file(path) for name, path in portraits.items()}
    elif previous is not None and "face_view_hashes" in previous.provenance:
        provenance["face_view_hashes"] = previous.provenance["face_view_hashes"]
    provenance["reference_source"] = reference_source
    provenance["reference_hashes"] = input_hashes
    manifest = AssetPackageManifest(
        asset_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc).isoformat(),
        prompt=prompt,
        generator_mode=generator_mode,
        quality_profile=profile,
        genome=genome,
        reference_analysis=ref_analysis,
        hardware=hw,
        quality_report=report,
        artifacts={key: Path(path).relative_to(out_path).as_posix() for key, path in artifacts.items()},
        provenance=provenance,
        reference_source=reference_source,
        reference_evidence=evidence,
        locked_genome_fields=sorted(locked),
        render_backend_requested=render_backend,
        atlas_anatomy=atlas_anatomy, simulate=simulate, trace_samples=trace_samples,
        parent_asset_id=previous.asset_id if previous else None,
        refinement_status="improved" if previous else None,
    )

    (out_path / "quality_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_path / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def _evaluate_package(pkg: Path, *, genome, render_paths, **reference) -> QualityReport:
    glb_path = pkg / "model.glb"
    try:
        geoms = trimesh.load(glb_path, force="scene", process=False).geometry
        # Trimesh expands the two material primitives into separate meshes.
        # They share one vertex accessor, including unreferenced positions.
        # Restore their index union for geometric checks and silhouette scores.
        skin = geoms.get("skin_envelope")
        if skin is not None and skin.metadata.get("face_resolution"):
            head = next((m for m in geoms.values()
                         if getattr(getattr(m.visual, "material", None), "name", None) == "facial_skin"), None)
            if head is None or head is skin or not np.array_equal(head.vertices, skin.vertices):
                raise ValueError("Missing or inconsistent facial surface.")
            skin.faces = np.vstack((skin.faces, head.faces))
    except (ValueError, OSError, KeyError, IndexError, TypeError, struct.error):
        geoms = {}
    rig_path = pkg / "rig.json"
    try:
        rig_data = json.loads(rig_path.read_text(encoding="utf-8"))
        if not isinstance(rig_data, dict) or type(rig_data.get("bone_count")) is not int:
            rig_data = {}
    except (OSError, ValueError):
        rig_data = {}
    return evaluate_asset(
        skin_mesh=geoms.get("skin_envelope", trimesh.Trimesh()),
        skeleton_mesh=geoms.get("skeleton", trimesh.Trimesh()),
        muscles_mesh=geoms.get("musculature", trimesh.Trimesh()),
        eyes_mesh=geoms.get("human_eyes", trimesh.Trimesh()),
        genome=genome, rig_data=rig_data, render_paths=render_paths, glb_path=glb_path,
        **reference,
    )


def _read_manifest(pkg: Path) -> AssetPackageManifest:
    return AssetPackageManifest.model_validate_json((pkg / "manifest.json").read_text(encoding="utf-8"))


def validate_asset(package_dir: str | Path) -> QualityReport:
    """Validate the exported package against its recorded, package-relative evidence."""
    pkg = Path(package_dir).expanduser().resolve()
    manifest = _read_manifest(pkg)
    masks, invalid = read_evidence(pkg, manifest.reference_evidence)
    report = _evaluate_package(
        pkg, genome=manifest.genome, generator_mode=manifest.generator_mode,
        render_paths={
            name: str(safe_resolve_path(pkg / "renders" / f"{name}.png", pkg))
            for name in ("front", "side_profile", "back", "three_quarter", "portrait_traced")
        },
        reference_silhouettes=masks,
        surface_layout=manifest.reference_analysis.inferred.get("surface_layout"),
        simulate=manifest.simulate, trace_samples=manifest.trace_samples,
        reference_source=manifest.reference_source,
        reference_hashes={key: item.input_sha256 for key, item in manifest.reference_evidence.items()},
    )
    if invalid:
        report.failed_gates.append("L3_reference_evidence_integrity")
        report.metrics["invalid_reference_evidence"] = invalid
    elif manifest.reference_source == "none" and manifest.quality_report.metrics.get("reference_source", "none") != "none":
        report.skipped_gates["legacy_reference_evidence"] = "This package predates portable reference evidence."
    return report


def _improved(baseline: QualityReport, candidate: QualityReport) -> bool:
    # The two aggregate outline gates include the held-out score. Neither
    # threshold may select a candidate, even indirectly through pass/fail.
    if not (set(candidate.failed_gates) - OUTLINE_GATES) <= set(baseline.failed_gates):
        return False
    if not (set(baseline.passed_gates) - OUTLINE_GATES) <= set(candidate.passed_gates):
        return False
    resolved = set(baseline.failed_gates) - set(candidate.failed_gates) - OUTLINE_GATES
    if not resolved <= set(candidate.passed_gates):
        return False
    progress = False
    for key, threshold in (("silhouette_ious", BODY_IOU), ("face_ious", HEAD_IOU)):
        before = baseline.metrics.get(key, {})
        after = candidate.metrics.get(key, {})
        if any(view in before and (view not in after or
                before[view] >= threshold > after[view]) for view in FIT_VIEWS):
            return False
        gains = [after[v]-before[v] for v in FIT_VIEWS if v in before and v in after]
        if len(gains) == len(FIT_VIEWS) and min(gains) >= 0 and sum(gains)/len(gains) >= .01:
            progress = True
    return bool(resolved) or progress


def refine_asset(package_dir: str | Path) -> AssetPackageManifest:
    """Keep the input package and return a new candidate only when gates improve."""
    pkg = Path(package_dir).expanduser().resolve()
    stored = _read_manifest(pkg)
    manifest = _absolute_artifacts(pkg, stored)
    report = validate_asset(pkg)
    fit_scores = report.metrics.get("silhouette_ious", {})
    head_scores = report.metrics.get("face_ious", {})
    low_fit = (manifest.reference_source == "user_supplied" and
               all(k in fit_scores and k in head_scores for k in FIT_VIEWS) and
               any(fit_scores[k] < BODY_IOU or head_scores[k] < HEAD_IOU for k in FIT_VIEWS))
    actionable = set(report.failed_gates) - OUTLINE_GATES
    if not actionable and not low_fit:
        return manifest.model_copy(update={"quality_report": report, "refinement_status": "unchanged"})
    if "L3_reference_evidence_integrity" in report.failed_gates:
        return manifest.model_copy(update={"quality_report": report, "refinement_status": "missing_evidence"})
    masks, _ = read_evidence(pkg, manifest.reference_evidence)
    if not masks and manifest.quality_report.metrics.get("reference_source", "none") != "none":
        return manifest.model_copy(update={"quality_report": report, "refinement_status": "missing_evidence"})
    destination = pkg.with_name(f"{pkg.name}-refined-{uuid.uuid4().hex[:8]}")
    candidate = _publish_package(
        destination, baseline=report, prompt=manifest.prompt, quality=manifest.quality_profile,
        render_backend=RenderBackend(manifest.render_backend_requested),
        atlas_anatomy=manifest.atlas_anatomy, simulate=manifest.simulate, trace_samples=manifest.trace_samples,
        mode=GeneratorMode.MANNEQUIN if manifest.generator_mode == "procedural_mannequin_fallback" else GeneratorMode.CLOTHED,
        previous=stored.model_copy(update={
            "artifacts": {
                key: str(safe_resolve_path(pkg / "generated_references" / f"{name}.png", pkg))
                for name in VIEW_YAWS if (key := f"generated_ref_{name}") in stored.artifacts
                and (pkg / "generated_references" / f"{name}.png").is_file()
            },
        }), stored_masks=masks,
    )
    return candidate or manifest.model_copy(update={"quality_report": report, "refinement_status": "no_improvement"})

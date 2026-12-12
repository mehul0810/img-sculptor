"""Closed-loop quantitative geometry, anatomy, GLB skinning, and silhouette IoU evaluator."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import trimesh

from img_sculptor.anatomy.atlas import SURFACE_LAYOUT
from img_sculptor.core.schemas import (
    AnatomyGenome,
    DefectItem,
    QualificationLevel,
    QualityReport,
)
from img_sculptor.pipeline.glb_skinner import validate_glb_with_khronos, verify_skinned_glb
from img_sculptor.pipeline.material_check import inspect_surface_materials
from img_sculptor.pipeline.renderer import render_silhouette_mask
from img_sculptor.vision.reference_fitter import (
    MASK_SIZE,
    VIEW_YAWS,
    ViewSilhouette,
    align_mask,
    canonical_view_mask,
    usable_mask,
    compute_face_crop_iou,
    compute_mask_iou,
)

BODY_IOU = .65
HEAD_IOU = .50
OUTLINE_GATES = {"L3_reference_silhouette_match", "L3_head_outline_match"}


def evaluate_asset(
    skin_mesh: trimesh.Trimesh,
    skeleton_mesh: trimesh.Trimesh,
    muscles_mesh: trimesh.Trimesh,
    eyes_mesh: trimesh.Trimesh,
    genome: AnatomyGenome,
    rig_data: Dict,
    render_paths: Dict[str, str],
    glb_path: Path,
    reference_silhouettes: Optional[Dict[str, ViewSilhouette]] = None,
    generator_mode: str = "procedural_mannequin_fallback",
    reference_source: str = "none",
    reference_hashes: Optional[Dict[str, str]] = None,
    surface_layout: Optional[str] = None,
    simulate: bool = False,
    trace_samples: int = 0,
) -> QualityReport:
    """Run quantitative quality gates and assign evidence-backed QualificationLevel."""
    passed: List[str] = []
    failed: List[str] = []
    defects: List[DefectItem] = []
    skipped: Dict[str, str] = {}

    skin_finite = bool(np.all(np.isfinite(skin_mesh.vertices)))
    skin_watertight = bool(skin_mesh.is_watertight)
    skin_faces = int(len(skin_mesh.faces))
    skin_verts = int(len(skin_mesh.vertices))
    skel_faces = int(len(skeleton_mesh.faces))
    musc_faces = int(len(muscles_mesh.faces))
    eyes_faces = int(len(eyes_mesh.faces))

    if skin_finite and skin_faces > 500:
        passed.append("L0_non_empty_valid_mesh")
    else:
        failed.append("L0_non_empty_valid_mesh")
        defects.append(DefectItem(
            code="INVALID_SKIN_MESH",
            severity="error",
            region="skin_envelope",
            message="Skin mesh is empty or contains non-finite coordinates.",
            suggested_fix="Rebuild skin envelope with valid finite rings.",
        ))

    if skin_watertight:
        passed.append("L1_skin_watertight")
    else:
        failed.append("L1_skin_watertight")
        defects.append(DefectItem(
            code="NON_WATERTIGHT_SKIN",
            severity="warning",
            region="skin_envelope",
            message="Skin mesh is not strictly watertight.",
            suggested_fix="Run mesh repair / fill_holes and weld close vertices.",
        ))

    bounds = skin_mesh.bounds
    measured_height_m = float(bounds[1][1] - bounds[0][1]) if bounds is not None and skin_finite else 0.0
    target_height_m = genome.height_cm / 100.0
    height_error_pct = abs(measured_height_m - target_height_m) / max(1e-4, target_height_m) * 100.0

    if height_error_pct <= 5.0:
        passed.append("L1_metric_height_accuracy")
    else:
        failed.append("L1_metric_height_accuracy")
        defects.append(DefectItem(
            code="HEIGHT_MISMATCH",
            severity="warning",
            region="global_proportions",
            message=f"Measured height {measured_height_m:.3f}m deviates {height_error_pct:.1f}% from target {target_height_m:.3f}m.",
            suggested_fix="Rescale mesh uniformly to match target height_cm.",
        ))

    has_layers = skel_faces > 100 and musc_faces > 100 and eyes_faces > 50
    has_rig = rig_data.get("bone_count", 0) >= 16
    if has_layers and has_rig:
        passed.append("L2_layered_anatomy_and_rig")
    else:
        failed.append("L2_layered_anatomy_and_rig")
        defects.append(DefectItem(
            code="INCOMPLETE_ANATOMY_OR_RIG",
            severity="error",
            region="anatomy_layers",
            message="Missing skeletal, muscular, ocular layer, or full joint hierarchy.",
            suggested_fix="Regenerate all anatomical layers and rig.",
        ))

    # Genuine glTF 2.0 skinning & animation clip verification
    glb_valid = glb_path.exists() and glb_path.stat().st_size > 1024
    surface_info = None
    if SURFACE_LAYOUT in (surface_layout, rig_data.get("surface_layout"), skin_mesh.metadata.get("surface_layout")):
        surface_info = inspect_surface_materials(glb_path, expected_face_size=rig_data.get("face_resolution"),
                                                 motion_rig=rig_data if simulate else None)
        if surface_info["ok"]:
            passed.append("L2_embedded_surface_materials")
        else:
            failed.append("L2_embedded_surface_materials")
            defects.append(DefectItem(
                code="INVALID_SURFACE_MATERIALS", severity="error", region="materials",
                message="Exported surface material validation failed: " + "; ".join(surface_info["errors"]),
                suggested_fix="Regenerate the embedded material maps, UVs and tangents.",
            ))
    try:
        skin_info = verify_skinned_glb(
            glb_path, anatomy_bindings=rig_data.get("anatomy_bindings")
        ) if glb_valid else {}
    except (ValueError, KeyError, IndexError, OSError, TypeError, AttributeError, StopIteration, struct.error):
        skin_info = {}
    khronos_res = validate_glb_with_khronos(glb_path) if glb_valid else None
    validator_status = "not_run"
    if khronos_res is None:
        skipped["L2_khronos_conformance"] = "External conformance check not enabled or GLB missing."
    elif khronos_res.get("execution_error"):
        validator_status = "execution_error"
        failed.append("L2_khronos_conformance")
    elif khronos_res["valid"] and khronos_res["numErrors"] == 0:
        validator_status = "passed"
        passed.append("L2_khronos_conformance")
    else:
        validator_status = "invalid"
        failed.append("L2_khronos_conformance")
    skinned_ok = (
        skin_info.get("skin_count", 0) >= 1
        and skin_info.get("joint_count", 0) >= 16
        and skin_info.get("has_joints_0", False)
        and skin_info.get("has_weights_0", False)
        and skin_info.get("morph_target_count", 0) >= 4
        and skin_info.get("animation_count", 0) >= 1
        and skin_info.get("lbs_deformation_check", {}).get("ok", False)
    )
    has_uv = hasattr(skin_mesh.visual, "uv") and skin_mesh.visual.uv is not None and len(skin_mesh.visual.uv) == skin_verts
    if has_uv and glb_valid and skinned_ok:
        passed.append("L2_skinned_glb_and_animation")
    else:
        failed.append("L2_skinned_glb_and_animation")
        defects.append(DefectItem(
            code="UNSKINNED_OR_INVALID_GLB",
            severity="error",
            region="rigging_export",
            message="Check the exported surface and anatomy joint bindings, weights and animation clips.",
            suggested_fix="Run attach_skin_and_animation_to_glb on exported GLB.",
        ))

    def valid_preview(path: str) -> bool:
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.width < 64 or image.height < 64:
                    return False
                image.verify()
                return True
        except (OSError, SyntaxError, Image.DecompressionBombError):
            return False

    required_views = {"front", "three_quarter", "side_profile", "back"}
    if trace_samples:
        required_views.add("portrait_traced")
    renders_ok = required_views <= render_paths.keys() and all(
        valid_preview(render_paths[name])
        for name in required_views
    )
    if renders_ok:
        passed.append("L2_multiview_renders_present")
    else:
        failed.append("L2_multiview_renders_present")

    silhouette_ious: Dict[str, float] = {}
    face_ious: Dict[str, float] = {}
    rejected_views = []
    if skin_finite and skin_faces:
        for name, view in (reference_silhouettes or {}).items():
            if name not in VIEW_YAWS or not usable_mask(view):
                rejected_views.append(name)
                continue
            canonical = canonical_view_mask(name, view)
            pred = render_silhouette_mask(skin_mesh, VIEW_YAWS[name], MASK_SIZE)
            ref_aligned = align_mask(canonical, MASK_SIZE)
            pred_aligned = align_mask(pred, MASK_SIZE)
            silhouette_ious[name] = compute_mask_iou(ref_aligned, pred_aligned)
            face_ious[name] = compute_face_crop_iou(ref_aligned, pred_aligned)

    hashes = reference_hashes or {}
    required = {"front", "side", "back", "three_quarter"}
    distinct = required <= hashes.keys() and len({hashes[name] for name in required}) == len(required)
    if reference_source != "user_supplied" or not distinct or not required <= silhouette_ious.keys():
        skipped["L3_reference_silhouette_match"] = (
            "Requires distinct usable front, side, back and a user-designated held-out view."
        )
    else:
        gates = (
            ("L3_reference_silhouette_match", silhouette_ious, BODY_IOU, "LOW_REFERENCE_SILHOUETTE_IOU"),
            ("L3_head_outline_match", face_ious, HEAD_IOU, "LOW_FACE_SILHOUETTE_IOU"),
        )
        for gate, scores, minimum, code in gates:
            if min(scores[name] for name in required) >= minimum:
                passed.append(gate)
            else:
                failed.append(gate)
                defects.append(DefectItem(
                    code=code, severity="warning", region="reference_fidelity",
                    message=f"One or more reference views fell below {minimum:.2f} silhouette overlap.",
                    suggested_fix="Check alignment and improve fitting on the front, side and back views.",
                ))
    skipped["L3_independent_likeness"] = "Independent facial likeness and anatomical fidelity checks are not implemented."

    level = QualificationLevel.L0_FUNCTIONAL
    if not any(gate.startswith(("L0_", "L1_")) for gate in failed):
        level = QualificationLevel.L1_STRUCTURALLY_VALID
        if not any(gate.startswith("L2_") for gate in [*failed, *skipped]):
            level = QualificationLevel.L2_PRODUCTION_PREPARED

    return QualityReport(
        qualification_level=level,
        passed_gates=passed,
        failed_gates=failed,
        skipped_gates=skipped,
        metrics={
            "functional_mesh": "L0_non_empty_valid_mesh" in passed,
            "generator_mode": generator_mode,
            "reference_source": reference_source,
            "capture_independence_verified": False,
            "skin_vertices": skin_verts,
            "skin_faces": skin_faces,
            "skin_watertight": skin_watertight,
            "skeleton_faces": skel_faces,
            "muscles_faces": musc_faces,
            "eyes_faces": eyes_faces,
            "rig_bone_count": rig_data.get("bone_count", 0),
            "glb_skin_count": skin_info.get("skin_count", 0),
            "glb_has_weights": skin_info.get("has_weights_0", False),
            "surface_materials": surface_info,
            "glb_morph_targets": skin_info.get("morph_target_count", 0),
            "glb_animations": skin_info.get("animation_names", []),
            "glb_lbs_deformation": skin_info.get("lbs_deformation_check", {}),
            "khronos_gltf_valid": khronos_res.get("valid") if khronos_res else None,
            "khronos_gltf_errors": khronos_res.get("numErrors") if khronos_res else None,
            "khronos_gltf_warnings": khronos_res.get("numWarnings") if khronos_res else None,
            "measured_height_m": round(measured_height_m, 4),
            "target_height_m": round(target_height_m, 4),
            "height_error_pct": round(height_error_pct, 2),
            "silhouette_ious": silhouette_ious,
            "mean_silhouette_iou": round(float(np.mean(list(silhouette_ious.values()))), 4) if silhouette_ious else 0.0,
            "synthetic_consistency_ious": silhouette_ious if reference_source.startswith("prompt_generated") else {},
            "unusable_reference_views": rejected_views,
            "face_ious": face_ious,
            "mean_face_iou": round(float(np.mean(list(face_ious.values()))), 4) if face_ious else 0.0,
            "khronos_status": validator_status,
            "glb_size_bytes": glb_path.stat().st_size if glb_path.exists() else 0,
        },
        defects=defects,
        notes=[
            "Body and head-outline overlap measure shape in projection. Likeness and anatomical fidelity remain unverified.",
            "L4-L5 require runtime engine playback verification (e.g. Last Hope / Godot / Unreal / Unity) and photorealistic scan/neural reconstruction.",
        ],
    )

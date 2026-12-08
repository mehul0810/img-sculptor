"""Closed-loop quantitative geometry, anatomy, GLB skinning, and silhouette IoU evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from img_sculptor.core.schemas import (
    AnatomyGenome,
    DefectItem,
    QualificationLevel,
    QualityReport,
)
from img_sculptor.pipeline.glb_skinner import validate_glb_with_khronos, verify_skinned_glb
from img_sculptor.pipeline.renderer import render_silhouette_mask
from img_sculptor.vision.reference_fitter import (
    ViewSilhouette,
    compute_face_crop_iou,
    compute_mask_iou,
)

_VIEW_YAW = {
    "front": 0.0,
    "three_quarter": 35.0,
    "side": 90.0,
    "back": 180.0,
}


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
) -> QualityReport:
    """Run quantitative quality gates and assign evidence-backed QualificationLevel."""
    passed: List[str] = []
    failed: List[str] = []
    defects: List[DefectItem] = []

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
    measured_height_m = float(bounds[1][1] - bounds[0][1])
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
    skin_info = verify_skinned_glb(glb_path) if glb_valid else {}
    khronos_res = validate_glb_with_khronos(glb_path) if glb_valid else None
    khronos_ok = (khronos_res is None) or (khronos_res.get("valid", False) and khronos_res.get("numErrors", 1) == 0)
    skinned_ok = (
        skin_info.get("skin_count", 0) >= 1
        and skin_info.get("joint_count", 0) >= 16
        and skin_info.get("has_joints_0", False)
        and skin_info.get("has_weights_0", False)
        and skin_info.get("morph_target_count", 0) >= 4
        and skin_info.get("animation_count", 0) >= 1
        and skin_info.get("lbs_deformation_check", {}).get("ok", False)
        and khronos_ok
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
            message="GLB is missing JOINTS_0/WEIGHTS_0 skinning or verification animation clip.",
            suggested_fix="Run attach_skin_and_animation_to_glb on exported GLB.",
        ))

    renders_ok = len(render_paths) >= 4 and all(Path(p).exists() and Path(p).stat().st_size > 500 for p in render_paths.values())
    if renders_ok:
        passed.append("L2_multiview_renders_present")
    else:
        failed.append("L2_multiview_renders_present")

    # Reference-driven untextured silhouette IoU evaluation (full-body & separate face crop)
    silhouette_ious: Dict[str, float] = {}
    face_ious: Dict[str, float] = {}
    mean_iou = 0.0
    mean_face_iou = 0.0
    if reference_silhouettes:
        for view_name, ref_sil in reference_silhouettes.items():
            yaw = _VIEW_YAW.get(view_name, 0.0)
            pred_mask = render_silhouette_mask(
                skin_mesh, yaw_deg=yaw, resolution=(ref_sil.mask.shape[1], ref_sil.mask.shape[0])
            )
            silhouette_ious[view_name] = compute_mask_iou(ref_sil.mask, pred_mask)
            face_ious[view_name] = compute_face_crop_iou(ref_sil.mask, pred_mask)
        mean_iou = round(float(np.mean(list(silhouette_ious.values()))), 4)
        mean_face_iou = round(float(np.mean(list(face_ious.values()))), 4)
        if mean_iou >= 0.65:
            passed.append("L3_reference_silhouette_match")
        else:
            failed.append("L3_reference_silhouette_match")
            defects.append(DefectItem(
                code="LOW_REFERENCE_SILHOUETTE_IOU",
                severity="warning",
                region="reference_fidelity",
                message=f"Mean untextured silhouette IoU {mean_iou:.3f} is below 0.65 threshold.",
                suggested_fix="Refine proportions/silhouette fitting against reference views.",
            ))
        if mean_face_iou >= 0.50:
            passed.append("L3_face_silhouette_match")
        else:
            failed.append("L3_face_silhouette_match")
            defects.append(DefectItem(
                code="LOW_FACE_SILHOUETTE_IOU",
                severity="warning",
                region="face_fidelity",
                message=f"Mean face-crop IoU {mean_face_iou:.3f} is below 0.50 threshold.",
                suggested_fix="Refine cranial/facial proportions against reference views.",
            ))
    else:
        failed.append("L3_reference_silhouette_match")
        defects.append(DefectItem(
            code="NO_REFERENCE_SILHOUETTE_EVIDENCE",
            severity="info",
            region="reference_fidelity",
            message="No reference silhouettes provided; mannequin fallback capped at L2.",
            suggested_fix="Provide front/side/back (+ held-out 3/4) reference views for L3 evaluation.",
        ))

    # Honest qualification level assignment
    if "L0_non_empty_valid_mesh" not in passed:
        level = QualificationLevel.L0_FUNCTIONAL
    elif not failed and generator_mode != "procedural_mannequin_fallback":
        level = QualificationLevel.L3_HIGH_FIDELITY
    elif "L2_layered_anatomy_and_rig" in passed and "L2_skinned_glb_and_animation" in passed:
        level = QualificationLevel.L2_PRODUCTION_PREPARED
    elif "L1_metric_height_accuracy" in passed:
        level = QualificationLevel.L1_STRUCTURALLY_VALID
    else:
        level = QualificationLevel.L0_FUNCTIONAL

    return QualityReport(
        qualification_level=level,
        passed_gates=passed,
        failed_gates=failed,
        metrics={
            "generator_mode": generator_mode,
            "reference_source": reference_source,
            "skin_vertices": skin_verts,
            "skin_faces": skin_faces,
            "skin_watertight": skin_watertight,
            "skeleton_faces": skel_faces,
            "muscles_faces": musc_faces,
            "eyes_faces": eyes_faces,
            "rig_bone_count": rig_data.get("bone_count", 0),
            "glb_skin_count": skin_info.get("skin_count", 0),
            "glb_has_weights": skin_info.get("has_weights_0", False),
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
            "mean_silhouette_iou": mean_iou,
            "face_ious": face_ious,
            "mean_face_iou": mean_face_iou,
            "glb_size_bytes": glb_path.stat().st_size if glb_path.exists() else 0,
        },
        defects=defects,
        notes=[
            "Procedural mannequin fallback is explicitly capped at L2 (Production-Prepared) and never claims L3+ photorealism.",
            "L4-L5 require runtime engine playback verification (e.g. Last Hope / Godot / Unreal / Unity) and photorealistic scan/neural reconstruction.",
        ],
    )

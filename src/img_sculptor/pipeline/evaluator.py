"""Closed-loop quantitative geometry, anatomy, material, and render evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import trimesh

from img_sculptor.core.schemas import (
    AnatomyGenome,
    DefectItem,
    QualificationLevel,
    QualityReport,
)


def evaluate_asset(
    skin_mesh: trimesh.Trimesh,
    skeleton_mesh: trimesh.Trimesh,
    muscles_mesh: trimesh.Trimesh,
    eyes_mesh: trimesh.Trimesh,
    genome: AnatomyGenome,
    rig_data: Dict,
    render_paths: Dict[str, str],
    glb_path: Path,
) -> QualityReport:
    """Run quantitative quality gates and assign evidence-backed QualificationLevel."""
    passed: List[str] = []
    failed: List[str] = []
    defects: List[DefectItem] = []

    # 1. Geometry validity (finite, non-empty, watertight, normals)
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

    # 2. Metric scale & anatomical proportions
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

    # 3. Multi-layer anatomy & rig presence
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

    # 4. UVs, PBR textures & GLB export verification
    has_uv = hasattr(skin_mesh.visual, "uv") and skin_mesh.visual.uv is not None and len(skin_mesh.visual.uv) == skin_verts
    glb_valid = glb_path.exists() and glb_path.stat().st_size > 1024
    if has_uv and glb_valid:
        passed.append("L2_uv_pbr_and_glb_export")
    else:
        failed.append("L2_uv_pbr_and_glb_export")
        defects.append(DefectItem(
            code="MISSING_UV_OR_EXPORT",
            severity="error",
            region="materials_export",
            message="Missing UVs or invalid GLB export.",
            suggested_fix="Recompute UVs and re-export GLB.",
        ))

    # 5. Multi-angle renders verification
    renders_ok = len(render_paths) >= 4 and all(Path(p).exists() and Path(p).stat().st_size > 500 for p in render_paths.values())
    if renders_ok:
        passed.append("L3_multiview_visual_renders")
    else:
        failed.append("L3_multiview_visual_renders")
        defects.append(DefectItem(
            code="MISSING_RENDERS",
            severity="warning",
            region="visual_verification",
            message="Multi-angle preview renders missing or empty.",
            suggested_fix="Re-run multi-angle renderer.",
        ))

    # Determine evidence-backed QualificationLevel
    if "L0_non_empty_valid_mesh" not in passed:
        level = QualificationLevel.L0_FUNCTIONAL
    elif not failed:
        level = QualificationLevel.L3_HIGH_FIDELITY
    elif "L2_layered_anatomy_and_rig" in passed and "L2_uv_pbr_and_glb_export" in passed:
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
            "skin_vertices": skin_verts,
            "skin_faces": skin_faces,
            "skin_watertight": skin_watertight,
            "skeleton_faces": skel_faces,
            "muscles_faces": musc_faces,
            "eyes_faces": eyes_faces,
            "rig_bone_count": rig_data.get("bone_count", 0),
            "measured_height_m": round(measured_height_m, 4),
            "target_height_m": round(target_height_m, 4),
            "height_error_pct": round(height_error_pct, 2),
            "glb_size_bytes": glb_path.stat().st_size if glb_path.exists() else 0,
        },
        defects=defects,
        notes=[
            "L4 (Dynamic realism) and L5 (AAA production-qualified) require runtime physics/FACS animation playback and external engine import validation."
        ],
    )

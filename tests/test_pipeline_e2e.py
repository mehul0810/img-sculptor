"""End-to-end tests: clothed fitter, no-image 4-view refs, mannequin fallback, Khronos GLB, and no-Blender mode."""

from pathlib import Path
import json
import os
import subprocess
import shutil
from PIL import Image
import trimesh

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.skin_envelope import build_skin_and_eyes
from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.schemas import AnatomyGenome, QualificationLevel, QualityProfile
from img_sculptor.pipeline.glb_skinner import validate_glb_with_khronos, verify_skinned_glb
from img_sculptor.pipeline.harness import create_asset, refine_asset, validate_asset
from img_sculptor.pipeline.renderer import render_silhouette_mask


def _assert_export_checks(report):
    assert not report.failed_gates
    assert {"L2_layered_anatomy_and_rig", "L2_skinned_glb_and_animation",
            "L2_multiview_renders_present"} <= set(report.passed_gates)
    if os.environ.get("IMG_SCULPTOR_VALIDATOR_DIR"):
        assert "L2_khronos_conformance" in report.passed_gates
        assert report.qualification_level == QualificationLevel.L2_PRODUCTION_PREPARED
    else:
        assert "L2_khronos_conformance" in report.skipped_gates
        assert report.qualification_level == QualificationLevel.L1_STRUCTURALLY_VALID


def test_solid_rectangle_does_not_falsely_pass_reference_gate(tmp_path: Path):
    """A flat solid-color image has no human silhouette and must NOT pass L3_reference_silhouette_match."""
    ref_img = tmp_path / "flat.png"
    Image.new("RGB", (256, 320), (205, 152, 120)).save(ref_img)

    out_dir = tmp_path / "flat_out"
    manifest = create_asset(
        prompt="Athletic female sprinter, 175cm",
        output_dir=out_dir,
        image_path=ref_img,
        quality=QualityProfile.DRAFT,
        mode="mannequin",
    )

    assert manifest.generator_mode == "procedural_mannequin_fallback"
    assert "L3_reference_silhouette_match" in manifest.quality_report.skipped_gates
    assert manifest.quality_report.metrics["mean_silhouette_iou"] == 0.0
    _assert_export_checks(manifest.quality_report)


def test_clothed_human_multiview_fitting_and_khronos_zero_warnings(tmp_path: Path):
    """Multi-view geometry is replayable and the exported GLB has real skinning."""
    target_genome = AnatomyGenome(height_cm=176.0, shoulder_to_hip_ratio=1.34, muscle_mass=0.75, body_fat=0.14)
    lm = compute_landmarks(target_genome)
    skin_ref, _ = build_skin_and_eyes(lm, target_genome, radial_segments=24)

    views = {}
    for name, yaw in (("front", 0.0), ("side", 90.0), ("back", 180.0), ("three_quarter", 35.0)):
        mask = render_silhouette_mask(skin_ref, yaw_deg=yaw, resolution=(256, 320))
        img = Image.fromarray((mask.astype("uint8") * 220) + 20).convert("RGB")
        p = tmp_path / f"{name}.png"
        img.save(p)
        views[name] = p

    out_dir = tmp_path / "survivor_out"
    manifest = create_asset(
        prompt="Fictional clothed survivor, 176cm, olive jacket",
        output_dir=out_dir,
        views=views,
        quality=QualityProfile.DRAFT,
        render_backend="software",
        mode="clothed",
    )

    assert manifest.generator_mode == "reference_driven_clothed_human"
    assert "L3_independent_likeness" in manifest.quality_report.skipped_gates
    assert manifest.quality_report.metrics["silhouette_ious"]["three_quarter"] >= 0.65
    assert manifest.quality_report.metrics["mean_face_iou"] >= 0.50
    _assert_export_checks(manifest.quality_report)

    glb_path = Path(manifest.artifacts["glb"])
    skin_info = verify_skinned_glb(glb_path)
    assert skin_info["skin_count"] == 1
    assert skin_info["joint_count"] == 20
    assert skin_info["has_joints_0"] is True
    assert skin_info["has_weights_0"] is True
    assert skin_info["morph_target_count"] == 4
    assert "walk_and_shoulder_bend" in skin_info["animation_names"]
    assert skin_info["lbs_deformation_check"]["ok"] is True
    assert skin_info["lbs_deformation_check"]["max_vertex_displacement_m"] > 0.03

    khronos = validate_glb_with_khronos(glb_path)
    if khronos is not None:
        assert khronos["valid"] is True
        assert khronos["numErrors"] == 0
        assert khronos["numWarnings"] == 0

    scene = trimesh.load(glb_path, force="scene")
    assert len(scene.geometry) == 4
    report = validate_asset(out_dir)
    assert "L2_skinned_glb_and_animation" in report.passed_gates
    assert report.passed_gates == manifest.quality_report.passed_gates
    assert report.failed_gates == manifest.quality_report.failed_gates
    assert report.metrics["silhouette_ious"] == manifest.quality_report.metrics["silhouette_ious"]
    relocated = tmp_path / "relocated"
    shutil.move(out_dir, relocated)
    for path in views.values():
        path.unlink()
    assert validate_asset(relocated) == report
    damaged = relocated / "renders" / "front.png"
    damaged.unlink()
    refined = refine_asset(relocated)
    assert refined.parent_asset_id == manifest.asset_id
    assert refined.reference_evidence == manifest.reference_evidence
    assert Path(refined.artifacts["glb"]).parent != relocated
    assert not damaged.exists()
    assert validate_asset(Path(refined.artifacts["glb"]).parent).failed_gates == refined.quality_report.failed_gates
    evidence_file = relocated / manifest.reference_evidence["side"].mask
    evidence_file.write_bytes(b"changed")
    assert "L3_reference_evidence_integrity" in validate_asset(relocated).failed_gates


def test_no_image_path_generates_consistent_multiview_references(tmp_path: Path, monkeypatch):
    """When no reference images are provided in auto mode, 4 consistent views are synthesized first."""
    def reject_subprocess(*args, **kwargs):
        raise AssertionError("Native generation and validation must stay in process.")

    monkeypatch.delenv("IMG_SCULPTOR_VALIDATOR_DIR", raising=False)
    monkeypatch.setattr(subprocess, "Popen", reject_subprocess)
    out_dir = tmp_path / "no_img_auto"
    manifest = create_asset(
        prompt="Fictional clothed survivor, 175cm, brown jacket, hazel eyes",
        output_dir=out_dir,
        quality=QualityProfile.DRAFT,
        mode="auto",
    )
    assert manifest.quality_report.metrics["reference_source"] == "prompt_generated_synthetic"
    assert not manifest.hardware.external_tools_probed
    assert manifest.quality_report.metrics["render_backend_used"] == "software_pbr"
    assert manifest.genome.skin_melanin == AnatomyGenome().skin_melanin
    replayed = validate_asset(out_dir)
    _assert_export_checks(replayed)
    assert "L2_embedded_surface_materials" in replayed.passed_gates
    assert replayed.metrics["surface_materials"]["ok"]
    assert Path(manifest.artifacts["surface_metallic"]).is_file()
    for k in ("front", "side", "back", "three_quarter"):
        assert Path(manifest.artifacts[f"generated_ref_{k}"]).exists()
    assert manifest.quality_report.metrics["mean_silhouette_iou"] >= 0.65
    assert "L3_reference_silhouette_match" in manifest.quality_report.skipped_gates
    assert manifest.quality_report.metrics["synthetic_consistency_ious"]
    assert refine_asset(out_dir).asset_id == manifest.asset_id
    serialized = json.loads((out_dir / "manifest.json").read_text())
    assert all(not Path(path).is_absolute() for path in serialized["artifacts"].values())


def test_works_without_blender_installed(tmp_path: Path, monkeypatch):
    """Explicitly verify pipeline succeeds when Blender is completely unavailable."""
    hw_no_blender = inspect_hardware().model_copy(update={"blender_path": None, "blender_version": None})
    monkeypatch.setattr("img_sculptor.pipeline.harness.inspect_hardware", lambda *, probe_tools: hw_no_blender)

    out_dir = tmp_path / "no_blender_out"
    manifest = create_asset(
        prompt="Fictional survivor, 174cm",
        output_dir=out_dir,
        quality=QualityProfile.DRAFT,
        render_backend="blender",
    )
    assert manifest.hardware.blender_path is None
    assert "software_pbr" in manifest.quality_report.metrics["render_backend_used"]
    assert Path(manifest.artifacts["glb"]).exists()
    assert Path(manifest.artifacts["render_front"]).exists()


def test_qualification_is_cumulative_and_validator_errors_are_visible(tmp_path, monkeypatch):
    from img_sculptor.pipeline import evaluator

    out_dir = tmp_path / "asset"
    create_asset("Fictional hiker", out_dir, quality=QualityProfile.DRAFT, mode="mannequin", render_backend="software")
    monkeypatch.setattr(evaluator, "validate_glb_with_khronos", lambda _: {"execution_error": "timed out"})
    report = validate_asset(out_dir)
    assert "L2_khronos_conformance" in report.failed_gates
    assert report.metrics["khronos_status"] == "execution_error"
    assert report.qualification_level == QualificationLevel.L1_STRUCTURALLY_VALID

    path = out_dir / "manifest.json"
    data = json.loads(path.read_text())
    data["genome"]["height_cm"] = 220
    path.write_text(json.dumps(data))
    monkeypatch.setattr(evaluator, "validate_glb_with_khronos", lambda _: None)
    report = validate_asset(out_dir)
    assert "L1_metric_height_accuracy" in report.failed_gates
    assert "L2_skinned_glb_and_animation" in report.passed_gates
    assert "L2_khronos_conformance" in report.skipped_gates
    assert report.qualification_level == QualificationLevel.L0_FUNCTIONAL

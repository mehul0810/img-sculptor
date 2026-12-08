"""End-to-end tests: clothed fitter, no-image 4-view refs, mannequin fallback, Khronos GLB, and no-Blender mode."""

from pathlib import Path
from PIL import Image
import trimesh

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.skin_envelope import build_skin_and_eyes
from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.schemas import AnatomyGenome, QualificationLevel, QualityProfile
from img_sculptor.pipeline.glb_skinner import validate_glb_with_khronos, verify_skinned_glb
from img_sculptor.pipeline.harness import create_asset, validate_asset
from img_sculptor.pipeline.renderer import render_silhouette_mask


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
    assert "L3_reference_silhouette_match" in manifest.quality_report.failed_gates
    assert manifest.quality_report.metrics["mean_silhouette_iou"] == 0.0
    assert manifest.quality_report.qualification_level == QualificationLevel.L2_PRODUCTION_PREPARED


def test_clothed_human_multiview_fitting_and_khronos_zero_warnings(tmp_path: Path):
    """Clothed human fitter achieves L3 on multi-view silhouettes and passes Khronos glTF-Validator cleanly."""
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
    assert "L3_reference_silhouette_match" in manifest.quality_report.passed_gates
    assert "L3_face_silhouette_match" in manifest.quality_report.passed_gates
    assert manifest.quality_report.metrics["silhouette_ious"]["three_quarter"] >= 0.65
    assert manifest.quality_report.metrics["mean_face_iou"] >= 0.50
    assert manifest.quality_report.qualification_level == QualificationLevel.L3_HIGH_FIDELITY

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


def test_no_image_path_generates_consistent_multiview_references(tmp_path: Path):
    """When no reference images are provided in auto mode, 4 consistent views are synthesized first."""
    out_dir = tmp_path / "no_img_auto"
    manifest = create_asset(
        prompt="Fictional clothed survivor, 175cm, brown jacket, hazel eyes",
        output_dir=out_dir,
        quality=QualityProfile.DRAFT,
        render_backend="software",
        mode="auto",
    )
    assert manifest.quality_report.metrics["reference_source"] == "prompt_generated_synthetic"
    for k in ("front", "side", "back", "three_quarter"):
        assert Path(manifest.artifacts[f"generated_ref_{k}"]).exists()
    assert manifest.quality_report.metrics["mean_silhouette_iou"] >= 0.65


def test_works_without_blender_installed(tmp_path: Path, monkeypatch):
    """Explicitly verify pipeline succeeds when Blender is completely unavailable."""
    hw_no_blender = inspect_hardware().model_copy(update={"blender_path": None, "blender_version": None})
    monkeypatch.setattr("img_sculptor.pipeline.harness.inspect_hardware", lambda: hw_no_blender)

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

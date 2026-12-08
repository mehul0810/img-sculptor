"""End-to-end vertical slice tests: multi-view silhouette fitting, skinned GLB, and honest gating."""

from pathlib import Path
from PIL import Image
import trimesh

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.skin_envelope import build_skin_and_eyes
from img_sculptor.core.schemas import AnatomyGenome, QualificationLevel, QualityProfile
from img_sculptor.pipeline.glb_skinner import verify_skinned_glb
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
    )

    assert manifest.generator_mode == "procedural_mannequin_fallback"
    assert "L3_reference_silhouette_match" in manifest.quality_report.failed_gates
    assert manifest.quality_report.metrics["mean_silhouette_iou"] == 0.0
    assert manifest.quality_report.qualification_level == QualificationLevel.L2_PRODUCTION_PREPARED


def test_multiview_silhouette_fitting_and_skinned_glb(tmp_path: Path):
    """Fit from front/side/back silhouettes, evaluate held-out 3/4 view, and verify skinned GLB."""
    target_genome = AnatomyGenome(height_cm=176.0, shoulder_to_hip_ratio=1.28, muscle_mass=0.70, body_fat=0.14)
    lm = compute_landmarks(target_genome)
    skin_ref, _ = build_skin_and_eyes(lm, target_genome, radial_segments=24)

    # Render synthetic ground-truth reference silhouettes (front, side, back + held-out 3/4)
    views = {}
    for name, yaw in (("front", 0.0), ("side", 90.0), ("back", 180.0), ("three_quarter", 35.0)):
        mask = render_silhouette_mask(skin_ref, yaw_deg=yaw, resolution=(256, 320))
        img = Image.fromarray((mask.astype("uint8") * 220) + 20).convert("RGB")
        p = tmp_path / f"{name}.png"
        img.save(p)
        views[name] = p

    out_dir = tmp_path / "survivor_out"
    manifest = create_asset(
        prompt="Fictional clothed survivor, 176cm",
        output_dir=out_dir,
        views=views,
        quality=QualityProfile.DRAFT,
    )

    # 1. Held-out 3/4 and multi-view silhouette IoU must pass >= 0.65
    assert "L3_reference_silhouette_match" in manifest.quality_report.passed_gates
    assert manifest.quality_report.metrics["silhouette_ious"]["three_quarter"] >= 0.65
    assert manifest.quality_report.metrics["mean_silhouette_iou"] >= 0.65

    # 2. Procedural mannequin fallback is still honestly capped at L2
    assert manifest.quality_report.qualification_level == QualificationLevel.L2_PRODUCTION_PREPARED

    # 3. Exported GLB must be genuinely skinned with JOINTS_0, WEIGHTS_0, and walk+shoulder animation
    glb_path = Path(manifest.artifacts["glb"])
    skin_info = verify_skinned_glb(glb_path)
    assert skin_info["skin_count"] == 1
    assert skin_info["joint_count"] == 20
    assert skin_info["has_joints_0"] is True
    assert skin_info["has_weights_0"] is True
    assert "walk_and_shoulder_bend" in skin_info["animation_names"]

    # 4. Validate reloads GLB cleanly
    scene = trimesh.load(glb_path, force="scene")
    assert len(scene.geometry) == 4
    report = validate_asset(out_dir)
    assert "L2_skinned_glb_and_animation" in report.passed_gates

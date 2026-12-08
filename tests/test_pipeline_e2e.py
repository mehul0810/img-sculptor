"""End-to-end vertical slice tests: prompt + image -> GLB -> validate -> refine."""

from pathlib import Path
from PIL import Image
import trimesh

from img_sculptor.core.schemas import QualificationLevel, QualityProfile
from img_sculptor.pipeline.harness import create_asset, refine_asset, validate_asset


def test_end_to_end_prompt_and_image_pipeline(tmp_path: Path):
    # Create a synthetic portrait-like test image
    ref_img = tmp_path / "ref.png"
    img = Image.new("RGB", (256, 320), (205, 152, 120))
    img.save(ref_img)

    out_dir = tmp_path / "character_out"
    manifest = create_asset(
        prompt="Athletic female sprinter, 175cm, warm olive skin, hazel eyes",
        output_dir=out_dir,
        image_path=ref_img,
        quality=QualityProfile.DRAFT,
    )

    assert manifest.reference_analysis.has_reference_image is True
    assert "sampled_skin_rgb" in manifest.reference_analysis.observed
    assert Path(manifest.artifacts["glb"]).exists()
    assert Path(manifest.artifacts["render_front"]).exists()
    assert Path(manifest.artifacts["render_three_quarter"]).exists()
    assert manifest.quality_report.qualification_level in (
        QualificationLevel.L2_PRODUCTION_PREPARED,
        QualificationLevel.L3_HIGH_FIDELITY,
    )

    # Re-load exported GLB and verify layers
    scene = trimesh.load(manifest.artifacts["glb"], force="scene")
    assert len(scene.geometry) == 4

    # Validate & refine
    report = validate_asset(out_dir)
    assert not report.failed_gates
    refined = refine_asset(out_dir)
    assert refined.quality_report.qualification_level == QualificationLevel.L3_HIGH_FIDELITY

"""Parity tests: Web API and CLI must run identical fitting, plus preserve explicit overrides."""

from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import trimesh

from img_sculptor.api import server
from img_sculptor.core.schemas import QualityProfile
from img_sculptor.pipeline.harness import create_asset
from img_sculptor.pipeline.renderer import render_silhouette_mask


def _build_independent_clothed_survivor_mesh() -> trimesh.Trimesh:
    """Build an independent clothed human mesh (jacket, trousers, boots, head) NOT from skin_envelope."""
    parts = [
        # Head + cap
        trimesh.creation.icosphere(subdivisions=2, radius=0.105).apply_translation([0.0, 1.65, 0.01]),
        # Neck
        trimesh.creation.cylinder(radius=0.055, height=0.12).apply_translation([0.0, 1.51, 0.0]),
        # Clothed jacket torso + backpack bulk
        trimesh.creation.box(extents=[0.40, 0.56, 0.24]).apply_translation([0.0, 1.18, 0.0]),
        trimesh.creation.box(extents=[0.28, 0.36, 0.14]).apply_translation([0.0, 1.22, -0.14]),
        # Sleeves (A-pose angled)
        trimesh.creation.cylinder(radius=0.058, height=0.58).apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(-18), [0, 0, 1])
        ).apply_translation([0.27, 1.15, 0.0]),
        trimesh.creation.cylinder(radius=0.058, height=0.58).apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(18), [0, 0, 1])
        ).apply_translation([-0.27, 1.15, 0.0]),
        # Trousers + boots
        trimesh.creation.cylinder(radius=0.088, height=0.86).apply_translation([0.11, 0.46, 0.0]),
        trimesh.creation.cylinder(radius=0.088, height=0.86).apply_translation([-0.11, 0.46, 0.0]),
        trimesh.creation.box(extents=[0.11, 0.09, 0.22]).apply_translation([0.11, 0.045, 0.05]),
        trimesh.creation.box(extents=[0.11, 0.09, 0.22]).apply_translation([-0.11, 0.045, 0.05]),
    ]
    return trimesh.util.concatenate(parts)


def _render_independent_views(tmp_path: Path) -> dict[str, Path]:
    mesh = _build_independent_clothed_survivor_mesh()
    views = {}
    for name, yaw in (("front", 0.0), ("side", 90.0), ("back", 180.0), ("three_quarter", 35.0)):
        mask = render_silhouette_mask(mesh, yaw_deg=yaw, resolution=(256, 320))
        img = Image.fromarray((mask.astype("uint8") * 200) + 30).convert("RGB")
        p = tmp_path / f"indep_{name}.png"
        img.save(p)
        views[name] = p
    return views


def test_web_api_and_cli_fitting_parity_and_explicit_overrides(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "api")
    views = _render_independent_views(tmp_path)
    prompt = "Fictional clothed survivor, 176cm"

    # 1. CLI / harness run
    cli_manifest = create_asset(
        prompt=prompt,
        output_dir=tmp_path / "cli_out",
        views=views,
        quality=QualityProfile.DRAFT,
        render_backend="software",
    )

    # 2. Web API run without manual overrides -> must match CLI exactly
    client = TestClient(server.app, base_url="http://localhost")
    with (
        open(views["front"], "rb") as f_front,
        open(views["side"], "rb") as f_side,
        open(views["back"], "rb") as f_back,
        open(views["three_quarter"], "rb") as f_held,
    ):
        resp = client.post(
            "/api/generate",
            data={"prompt": prompt, "quality": "draft", "render_backend": "software"},
            files={
                "front": ("front.png", f_front, "image/png"),
                "side": ("side.png", f_side, "image/png"),
                "back": ("back.png", f_back, "image/png"),
                "held_out": ("three_quarter.png", f_held, "image/png"),
            },
        )
    assert resp.status_code == 200
    api_manifest = resp.json()["manifest"]

    assert api_manifest["genome"] == cli_manifest.genome.model_dump()
    assert api_manifest["quality_report"]["metrics"]["silhouette_ious"] == cli_manifest.quality_report.metrics["silhouette_ious"]
    assert api_manifest["quality_report"]["metrics"]["face_ious"] == cli_manifest.quality_report.metrics["face_ious"]
    assert api_manifest["quality_report"]["metrics"]["mean_face_iou"] > 0.35
    assert "three_quarter" in api_manifest["quality_report"]["metrics"]["silhouette_ious"]
    assert "three_quarter" in api_manifest["quality_report"]["metrics"]["face_ious"]

    # 3. Web API with explicit overrides -> locked overrides must be preserved
    with open(views["front"], "rb") as f_front, open(views["side"], "rb") as f_side:
        resp_ovr = client.post(
            "/api/generate",
            data={
                "prompt": prompt,
                "quality": "draft",
                "render_backend": "software",
                "height_cm": "188.0",
                "muscle_mass": "0.85",
            },
            files={
                "front": ("front.png", f_front, "image/png"),
                "side": ("side.png", f_side, "image/png"),
            },
        )
    assert resp_ovr.status_code == 200
    ovr_genome = resp_ovr.json()["manifest"]["genome"]
    assert ovr_genome["height_cm"] == 188.0
    assert ovr_genome["muscle_mass"] == 0.85

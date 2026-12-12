"""End-to-end checks for the local surface, fitting and qualification contracts."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from img_sculptor.anatomy.atlas import SURFACE_LAYOUT, atlas_uv, generate_clothed_textures
from img_sculptor.anatomy.clothed_fitter import build_clothed_human_mesh, parse_clothing_spec
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.anatomy.trousers import build_trousers
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, QualificationLevel, QualityReport
from img_sculptor.pipeline.exporter import export_asset_package
from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb, _write_glb
from img_sculptor.pipeline.harness import _apply_materials, _improved
from img_sculptor.pipeline.material_check import inspect_surface_materials
from img_sculptor.pipeline.renderer import render_silhouette_mask
from img_sculptor.vision.prompt_parser import parse_prompt_to_genome


def test_outfit_and_skin_are_independent():
    prompt = "brown jacket, black hair, blue eyes, grey trousers"
    genome = parse_prompt_to_genome(prompt)
    assert genome.skin_melanin == AnatomyGenome().skin_melanin
    assert genome.iris_hue == "blue"
    clothing = parse_clothing_spec(prompt, {"jacket_rgb": [0, 0, 0], "boot_rgb": [44, 33, 22]})
    assert clothing.jacket_rgb == (84, 56, 38)
    assert clothing.boot_rgb == (44, 33, 22)
    assert clothing.trouser_rgb != clothing.jacket_rgb
    trial = generate_clothed_textures(genome, clothing, size=256)
    assert np.array_equal(trial.albedo, generate_clothed_textures(genome, clothing, size=256).albedo)
    for name, expected in (("metal", 217), ("skin", 0), ("trousers", 0)):
        u, v = atlas_uv(name, np.array([[.5, .5]]))[0]
        assert trial.metallic.getpixel((int(u*256), int((1-v)*256))) == expected


@pytest.mark.parametrize("pose", list(PosePreset))
def test_trousers_form_one_closed_surface(pose):
    genome = AnatomyGenome(pose=pose)
    _, garment, uv = build_trousers(compute_landmarks(genome), genome, 20)
    assert garment.is_volume and garment.euler_number == 2
    assert garment.body_count == 1
    assert np.all(garment.area_faces > 0)
    assert uv.shape == (len(garment.vertices), 2)


def test_native_glb_keeps_local_eye_and_hand_maps_and_rejects_damage(tmp_path: Path):
    genome = AnatomyGenome(pose=PosePreset.T_POSE)
    lm = compute_landmarks(genome)
    clothing = parse_clothing_spec("clothed hiker")
    mesh, eyes = build_clothed_human_mesh(lm, genome, clothing, radial_segments=20)
    assert mesh.is_volume and eyes.is_volume
    mask = render_silhouette_mask(mesh, 0, (144, 180))
    assert not mask[:, [0, -1]].any()
    rig = build_rig_metadata(lm)
    rig.update(surface_bindings=mesh.metadata["surface_bindings"], surface_layout=SURFACE_LAYOUT)
    muscles, skeleton = trimesh.creation.box(), trimesh.creation.box()
    textures = generate_clothed_textures(genome, clothing, 256)
    _apply_materials(mesh, eyes, muscles, skeleton, genome, 256, textures)
    export_asset_package(tmp_path, mesh, eyes, muscles, skeleton, textures, rig)
    path = tmp_path/"model.glb"
    info = inspect_surface_materials(path)
    assert info["ok"], info
    assert set(info["eye_uv_ranges"]) == {"left", "right"}
    doc, binary = _read_glb(path)
    nodes = {node["name"]: node for node in doc["nodes"] if "mesh" in node}
    skin = doc["meshes"][nodes["skin"]["mesh"]]
    assert skin["extras"]["surface_layout"] == SURFACE_LAYOUT
    prim = skin["primitives"][0]
    positions = _read_accessor(doc, binary, prim["attributes"]["POSITION"])
    uv = _read_accessor(doc, binary, prim["attributes"]["TEXCOORD_0"])
    uv[:, 1] = 1-uv[:, 1]
    assert np.allclose(uv, mesh.visual.uv, atol=1e-6)
    # No triangle may sample the entire width of a cylindrical chart at its seam.
    assert np.max(np.ptp(uv[mesh.faces, 0], axis=1)) < .40
    for side in ("L", "R"):
        hand = np.abs(positions[:, 0]) > abs(lm.joints[f"wrist_{side}"][0])+.025
        hand &= positions[:, 0] * (1 if side == "L" else -1) > 0
        assert hand.any()
        assert np.all((uv[hand, 0] > .75) & (uv[hand, 1] > .25) & (uv[hand, 1] < .5))
    del doc["materials"][prim["material"]]["normalTexture"]
    _write_glb(path, doc, binary)
    assert not inspect_surface_materials(path)["ok"]


def test_held_out_score_cannot_select_a_candidate():
    def report(fit, held):
        gate = "L3_reference_silhouette_match"
        return QualityReport(
            qualification_level=QualificationLevel.L1_STRUCTURALLY_VALID,
            failed_gates=[gate] if min(fit, held) < .65 else [],
            passed_gates=[gate] if min(fit, held) >= .65 else [],
            metrics={"silhouette_ious": dict(front=fit, back=fit, side=fit, three_quarter=held)},
        )
    assert not _improved(report(.75, .60), report(.75, .80))
    assert _improved(report(.75, .80), report(.80, .60))
    assert not _improved(report(.75, .60), report(.55, .90))

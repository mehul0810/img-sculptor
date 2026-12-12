"""Dedicated facial maps must survive export, replay and Studio requests."""
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from img_sculptor import cli
from img_sculptor.anatomy.face_surface import face_size, select_pigment
from img_sculptor.api import server
from img_sculptor.core.schemas import AnatomyGenome, QualityProfile
from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb, _write_glb
from img_sculptor.pipeline.harness import validate_asset
from img_sculptor.pipeline.material_check import inspect_surface_materials
from img_sculptor.pipeline.raster import _corneal_light


def test_defaults_and_bounded_face_options():
    genome = AnatomyGenome()
    assert [face_size(genome, q) for q in QualityProfile] == [0, 0, 2048, 4096, 4096]
    assert face_size(AnatomyGenome(face_resolution=8192), QualityProfile.ULTRA) == 8192
    assert select_pigment(AnatomyGenome(age_years=54)) == "mature"
    assert select_pigment(AnatomyGenome(biological_dimorphism=.75)) == "adult_b"
    for settings in ({"face_resolution": 9999}, {"skin_template": "../missing"},
                     {"skin_seed": -1}, {"pore_detail": 1.01}):
        with pytest.raises(ValueError):
            AnatomyGenome(**settings)


def test_eye_highlights_move_with_light():
    normals = np.eye(3)
    key = np.array([.45, .55, .7])
    half = key / np.linalg.norm(key) + [0., 0., 1.]
    normals[0] = half / np.linalg.norm(half)
    roughness = np.full(3, .085)
    studio = _corneal_light(normals, roughness, "studio")
    grazing = _corneal_light(normals, roughness, "grazing")
    assert studio[0] > .8 and grazing[0] < .1


def test_studio_face_settings_and_glb_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path)
    client = TestClient(server.app, base_url="http://localhost")
    data = dict(prompt="Fictional adult hiker", quality="draft", skin_template="adult_b",
                face_resolution="1024", skin_seed="7", pore_detail=".85")
    for bad in ({"skin_seed": "-1"}, {"face_resolution": "9500"}, {"skin_template": "../"},
                {"mode": "mannequin"}, {"pore_detail": "1.1"}):
        assert client.post("/api/generate", data={**data, **bad}).status_code == 422
    assert not list(tmp_path.iterdir())
    response = client.post("/api/generate", data=data)
    assert response.status_code == 200, response.text
    manifest = response.json()["manifest"]
    assert manifest["reference_analysis"]["inferred"]["face_material"] == {
        "resolution": 1024, "template": "adult_b", "seed": 7, "pore_detail": .85,
        "detail_source": "procedural_with_height_sample",
    }
    assert manifest["provenance"]["skin_relief"]["license"] == "CC0-1.0"
    assert "skin_relief" not in manifest["reference_analysis"]["observed"]
    folder = tmp_path / response.json()["job_id"]
    assert not validate_asset(folder).failed_gates
    for name in ("height", "pigment", "melanin", "hemoglobin", "roughness"):
        with Image.open(folder / manifest["artifacts"]["face_"+name]) as img:
            assert img.size == (1024, 1024) and img.mode == "L"
            lo, hi = img.getextrema()
            assert lo < hi
    glb = folder / "model.glb"
    doc, binary = _read_glb(glb)
    surface = next(m for m in doc["meshes"] if m["name"] == "skin_envelope")
    body, head = surface["primitives"]
    assert body["targets"] == head["targets"] and body["attributes"] == head["attributes"]
    first, end = surface["extras"]["face_range"]
    coords = _read_accessor(doc, binary, head["attributes"]["TEXCOORD_0"])[first:end]
    assert np.ptp(coords, axis=0).min() > .85
    pbr = doc["materials"][head["material"]]
    for binding, label in [(pbr["normalTexture"], "normal"),
                           (pbr["pbrMetallicRoughness"]["baseColorTexture"], "albedo"),
                           (pbr["pbrMetallicRoughness"]["metallicRoughnessTexture"], "metallic_roughness")]:
        image = doc["images"][doc["textures"][binding["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        offset = view["byteOffset"]
        embedded = binary[offset:offset+view["byteLength"]]
        assert embedded == (folder / manifest["artifacts"]["face_"+label]).read_bytes()
    head["indices"] = body["indices"]
    _write_glb(glb, doc, binary)
    assert not inspect_surface_materials(glb)["ok"]
    assert "L2_embedded_surface_materials" in validate_asset(folder).failed_gates


@pytest.mark.parametrize("flag,value", [("--skin-seed", "-1"), ("--pore-detail", "nan"),
                                        ("--face-resolution", "6000"), ("--skin-template", "other")])
def test_invalid_cli_inputs_write_nothing(tmp_path: Path, flag, value):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["create", "--output", str(tmp_path/"result"), flag, value])
    assert exit_info.value.code == 2 and not (tmp_path/"result").exists()

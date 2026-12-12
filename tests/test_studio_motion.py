"""Studio forwards the opt-in motion request and rejects unsupported modes."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from img_sculptor.api import server
from img_sculptor.core.schemas import GeneratorMode


class _Manifest:
    def __init__(self, output, simulate):
        self.artifacts = {"glb": str(Path(output) / "model.glb")}
        self.simulate = simulate

    def model_dump(self, mode="json"):
        return {"hardware": {"blender_path": "/local/optional/tool"},
                "simulate": self.simulate, "artifacts": self.artifacts}


@pytest.mark.parametrize("field,expected", [(None, False), ("false", False), ("true", True)])
def test_studio_forwards_motion_and_preserves_local_artifact_urls(tmp_path, monkeypatch, field, expected):
    calls = []

    def create(prompt, output, **kwargs):
        calls.append((prompt, output, kwargs))
        return _Manifest(output, kwargs["simulate"])

    monkeypatch.setattr(server, "create_asset", create)
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "outputs")
    client = TestClient(server.app, base_url="http://localhost")
    form = {"prompt": "Hiker", "quality": "draft"}
    if field is not None:
        form["simulate"] = field
    result = client.post("/api/generate", data=form)
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["manifest"]["simulate"] is expected
    assert data["manifest"]["hardware"]["blender_path"] is None
    assert data["manifest"]["artifacts"] == {"glb": "model.glb"}
    assert data["glb_url"] == f"/api/models/{data['job_id']}/model.glb"
    assert len(calls) == 1 and calls[0][2]["simulate"] is expected
    assert calls[0][2]["mode"] == GeneratorMode.AUTO


def test_invalid_and_mannequin_motion_do_not_start_generation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(server, "create_asset", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "outputs")
    client = TestClient(server.app, base_url="http://localhost")
    rejected = client.post("/api/generate", data={"simulate": "true", "mode": "mannequin"})
    assert rejected.status_code == 422
    assert "clothed mode" in rejected.json()["detail"]
    rejected = client.post("/api/generate", data={"simulate": "unexpected"})
    assert rejected.status_code == 422
    rejected = client.post("/api/generate", data={"simulate": "true"},
                           headers={"Origin": "http://elsewhere"})
    assert rejected.status_code == 403
    assert calls == [] and not (tmp_path / "outputs").exists()


def test_studio_generates_and_serves_dynamic_glb(tmp_path, monkeypatch):
    from img_sculptor.pipeline.glb_skinner import _read_glb

    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setenv("IMG_SCULPTOR_DATA_DIR", str(tmp_path / "data"))
    client = TestClient(server.app, base_url="http://localhost")
    response = client.post("/api/generate", data={
        "prompt": "Fictional hiker, brown jacket",
        "quality": "draft",
        "simulate": "true",
    })
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["manifest"]["simulate"] is True
    doc, _ = _read_glb(server.OUTPUTS_DIR / job["job_id"] / "model.glb")
    assert {a["name"] for a in doc["animations"]} >= {
        "walk_and_shoulder_bend", "walk_with_dynamics",
    }
    animation = next(a for a in doc["animations"] if a["name"] == "walk_with_dynamics")
    assert "weights" in {c["target"]["path"] for c in animation["channels"]}
    downloaded = client.get(job["glb_url"])
    assert downloaded.status_code == 200 and downloaded.content[:4] == b"glTF"

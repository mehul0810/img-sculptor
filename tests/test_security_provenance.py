"""Security, path traversal, and provenance tests."""

from pathlib import Path
import pytest

from img_sculptor.core.provenance import safe_resolve_path, validate_image_file


def test_path_traversal_blocked(tmp_path: Path):
    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path / ".." / "etc" / "passwd", base_dir=tmp_path)


def test_invalid_image_extension_rejected(tmp_path: Path):
    bad = tmp_path / "script.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        validate_image_file(bad)


def test_studio_validates_and_bounds_uploads(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from img_sculptor.api import server

    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path / "packages")
    client = TestClient(server.app, base_url="http://localhost")
    assert client.get("/").status_code == 200
    assert "unpkg" not in client.get("/").text
    assert client.get("/studio-assets/build/three.module.min.js").status_code == 200
    bad_image = client.post("/api/generate", files={"front": ("front.png", b"invalid", "image/png")})
    assert bad_image.status_code == 422
    bad_quality = client.post("/api/generate", data={"quality": "unknown"})
    assert bad_quality.status_code == 422
    other_origin = client.post("/api/generate", headers={"Origin": "http://other.invalid"})
    assert other_origin.status_code == 403

    monkeypatch.setattr(server, "MAX_IMAGE_BYTES", 16)
    assert client.post("/api/generate", files={"front": ("front.png", b"x" * 17)}).status_code == 413
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 20)
    assert client.post("/api/generate", files={
        "front": ("front.png", b"x" * 12), "side": ("side.png", b"x" * 12),
    }).status_code == 413
    monkeypatch.setattr(server, "MAX_REQUEST_BYTES", 100)
    assert client.post("/api/generate", files={"front": ("front.png", b"x")}).status_code == 413
    assert not server.OUTPUTS_DIR.exists()

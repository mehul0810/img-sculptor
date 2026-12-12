import numpy as np
from PIL import Image
import pytest

from img_sculptor.pipeline.harness import create_asset
from img_sculptor.vision.face_fit import estimate_face_offsets


def _fixture(path, side=False):
    # Known scale of 4,000 pixels per nominal body height.
    y, x = np.indices((520, 580))
    rgb = np.full((520, 580, 3), 255, np.uint8)
    if side:
        edge = 445+41*np.exp(-((y-340)/29)**2)
        mask = (x > 65) & (x < edge)
    else:
        mask = abs(x-290) < 181
    rgb[mask] = [176, 127, 98]
    if not side:
        rgb[((abs(x-290)-72)**2+(y-264)**2) < 12**2] = [25, 20, 18]
        rgb[(abs(x-290)<67) & (abs(y-406)<6)] = [82, 31, 27]
    Image.fromarray(rgb).save(path)
    return path


def test_independent_face_views_carry_cues_without_body_silhouettes(tmp_path):
    front = _fixture(tmp_path/'front.png')
    side = _fixture(tmp_path/'side.png', True)
    info = {}
    result = estimate_face_offsets(None, None, portraits={'front': front, 'side': side},
                                   diagnostics=info)
    assert info['closeup_used'] == {'front': True, 'side': True}
    assert result['nose_depth'] > 0 and result['eye_spacing'] > 0
    with Image.open(side) as image:
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path/'flipped.png')
    other = estimate_face_offsets(None, None, portraits={'side': tmp_path/'flipped.png'})
    assert other['nose_depth'] == result['nose_depth']


def test_uncertain_crop_falls_back_and_full_body_duplicates_are_rejected(tmp_path):
    file = _fixture(tmp_path/'sample.png')
    empty = tmp_path / 'empty.png'
    Image.new('RGB', (400, 450), 'white').save(empty)
    info = {}
    result = estimate_face_offsets(None, None, portraits={'front': empty, 'side': empty},
                                   diagnostics=info)
    assert not result and info['closeup_used'] == {'front': False, 'side': False}
    for view in ('front','three_quarter'):
        with pytest.raises(ValueError, match='distinct'):
            create_asset('adult', tmp_path/'out', views={'front': empty, view: file},
                         face_views={'front': file})
    with pytest.raises(ValueError, match="full-body"):
        create_asset('adult', tmp_path/'out', face_views={'front': file})
    assert not (tmp_path/'out').exists()


def test_studio_separates_closeups_and_preserves_combined_limit(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from img_sculptor.api import server
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path/"api")
    client = TestClient(server.app, base_url="http://localhost")
    front = _fixture(tmp_path/"front.png").read_bytes()
    profile = _fixture(tmp_path/"side.png", True).read_bytes()
    files = {"front": ("body.png", b"body"), "face_front": ("front.png", front),
             "face_side": ("side.png", profile)}
    received = []
    def capture(prompt, path, *, views, face_views, **kw):
        assert list(views) == ["front"] and views["front"].read_bytes() == b"body"
        assert face_views["front"].read_bytes() == front
        assert face_views["side"].read_bytes() == profile
        received.extend(face_views.values())
        raise ValueError("Recorded distinct input files")
    monkeypatch.setattr(server, "create_asset", capture)
    def generate():
        return client.post("/api/generate", data={"prompt":"fictional hiker"}, files=files)
    response = generate()
    assert response.status_code == 422 and "Recorded distinct" in response.text
    assert len(received) == 2 and not any(p.exists() for p in received)
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", len(front)+len(profile)+3)
    assert generate().status_code == 413
    assert len(received) == 2

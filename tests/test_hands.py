import numpy as np
import pytest

from img_sculptor.anatomy.hands import build_hand
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


@pytest.mark.parametrize("pose", list(PosePreset))
@pytest.mark.parametrize("height", [120., 175., 220.])
def test_hands_are_single_closed_surfaces_with_mirrored_wrist_attachment(pose, height):
    landmarks = compute_landmarks(AnatomyGenome(pose=pose, height_cm=height))
    meshes = []
    for side in ("L", "R"):
        wrist = np.asarray(landmarks.joints[f"wrist_{side}"])
        mesh, uv = build_hand(wrist, landmarks.joints[f"elbow_{side}"], landmarks.total_height, side)
        assert mesh.is_volume and mesh.body_count == 1
        assert mesh.area_faces.min() > 0
        assert np.isfinite(mesh.vertex_normals).all()
        assert np.allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1.)
        assert uv.shape == (len(mesh.vertices), 2)
        assert ((0 <= uv) & (uv <= 1)).all()
        assert np.linalg.norm(mesh.vertices - wrist, axis=1).min() < .035 * height/170.
        meshes.append(mesh)
    # Both hands share a shape. Only x is reflected across the sagittal plane.
    assert np.allclose(meshes[0].vertices * [-1, 1, 1], meshes[1].vertices)

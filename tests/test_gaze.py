import numpy as np
import pytest

from img_sculptor.anatomy.gaze import gaze_targets
from img_sculptor.anatomy.head import _eyes
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome


def test_gaze_moves_one_fitted_eye_and_rotates_normals_without_squashing():
    genome = AnatomyGenome()
    eye = _eyes(compute_landmarks(genome), genome, {"eye_spacing": .021}, 96)
    p, n = np.asarray(eye.vertices), np.asarray(eye.vertex_normals)
    targets = list(gaze_targets(p, n))
    assert len(targets) == 8
    for name, dp, dn in targets:
        side = p[:, 0] > 0 if name.endswith("_L") else p[:, 0] < 0
        assert not dp[~side].any() and not dn[~side].any()
        center = p[side].mean(axis=0)
        moved = (p+dp)[side]
        np.testing.assert_allclose(moved.mean(axis=0), center, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(moved-center, axis=1),
                                   np.linalg.norm(p[side]-center, axis=1), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(n+dn, axis=1), 1., atol=1e-6)
        axis, sign = {"left": (0, 1), "right": (0, -1), "up": (1, 1),
                      "down": (1, -1)}[name.split("_")[1]]
        assert sign*dp[side][np.argmax(p[side, 2]), axis] > .0005


def test_gaze_rejects_a_missing_eye():
    with pytest.raises(ValueError, match="separated"):
        list(gaze_targets(np.ones((10, 3)), np.ones((10, 3))))

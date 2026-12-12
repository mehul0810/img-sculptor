"""Regression checks for the closed, surface-anchored native groom."""
import numpy as np
from scipy.spatial import cKDTree

from img_sculptor.anatomy.head import _groom, _scalp


def test_hair_roots_and_tips_stay_near_the_scalp():
    steps = 96
    cap, _, _ = _scalp(steps)
    parts = _groom(steps, lambda points: points, 1.)
    assert len(parts) == 4  # scalp, tail, tie and strands
    for _, mesh, uv in parts:
        assert np.isfinite(mesh.vertices).all()
        assert np.isfinite(uv).all()
        assert len(uv) == len(mesh.vertices)
        assert mesh.is_watertight

    strand_mesh, uv = parts[-1][1:]
    count = steps + steps // 4
    start = steps * 2
    paths = strand_mesh.vertices.reshape(-1, 16, 4, 3)[start:start+count]
    centers = paths.mean(axis=2)
    distance, _ = cKDTree(cap.reshape(-1, 3)).query(centers.reshape(-1, 3))
    assert distance.max() < .12
    assert np.max(np.ptp(paths[:, 0, :, :], axis=1)) < .001
    assert np.max(np.ptp(paths[:, -1, :, :], axis=1)) < .001
    assert uv.min() >= 0 and uv.max() <= 1


def test_groom_is_reproducible_and_bounded_at_supported_sizes():
    for steps in (72, 96, 112):
        parts = _groom(steps, lambda points: points, 1.)
        repeat = _groom(steps, lambda points: points, 1.)
        hair = parts[-1][1]
        assert np.array_equal(hair.vertices, repeat[-1][1].vertices)
        # Keep generated strands proportional to the existing high profile.
        assert len(hair.vertices) <= 64 * (4 * steps)
        assert len(hair.faces) < 8 * len(hair.vertices)

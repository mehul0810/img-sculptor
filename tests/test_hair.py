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
    count = steps * 2 + steps // 2
    start = steps * 12
    all_paths = strand_mesh.vertices[:(start+count)*12*4].reshape(-1, 12, 4, 3)
    # Every scalp fiber follows the cap with bounded lift, for actual strand
    # geometry that survives export rather than relying on a painted texture.
    scalp_paths = all_paths[:start].mean(axis=2)
    assert len(scalp_paths) == 12 * steps
    scalp_distance, _ = cKDTree(cap.reshape(-1, 3)).query(scalp_paths.reshape(-1, 3))
    assert scalp_distance.max() < .15
    assert np.all(np.linalg.norm(np.diff(scalp_paths, axis=1), axis=2).sum(axis=1) > .35)
    paths = all_paths[start:start+count]
    centers = paths.mean(axis=2)
    distance, _ = cKDTree(cap.reshape(-1, 3)).query(centers.reshape(-1, 3))
    assert distance.max() < .18
    assert np.max(np.ptp(paths[:, 0, :, :], axis=1)) < .001
    assert np.max(np.ptp(paths[:, -1, :, :], axis=1)) < .001
    assert uv.min() >= 0 and uv.max() <= 1


def test_groom_is_reproducible_and_bounded_at_supported_sizes():
    for steps in (72, 96, 112):
        parts = _groom(steps, lambda points: points, 1.)
        repeat = _groom(steps, lambda points: points, 1.)
        hair = parts[-1][1]
        assert np.array_equal(hair.vertices, repeat[-1][1].vertices)
        # Twelve scalp fibers per angular step plus a bounded fringe and tail.
        assert len(hair.vertices) <= 48 * (19 * steps)
        assert len(hair.faces) < 8 * len(hair.vertices)


def test_sheen_follows_strand_axis_without_changing_neighboring_materials():
    from img_sculptor.pipeline.raster import _hair_directions, _hair_light

    vertices = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]])
    faces = np.tile([0,1,2], (3,1))
    uv = np.array([[[0.,0.], [1.,0.], [0.,1.]],
                   [[.3,0.], [.3,0.], [.3,1.]],
                   [[0.,0.], [1.,0.], [0.,1.]]])
    bounds = np.array([[.5,.25,.75,.5], [.5,.25,.75,.5], [0.,.5,.5,1.]])
    axes = _hair_directions(vertices, faces, uv, bounds)
    np.testing.assert_allclose(axes[0], [0., 1., 0.])
    assert axes[1,1] > .8 and not np.any(axes[2])
    assert _hair_directions(vertices, faces, uv, None) is None
    spec = np.full((3,3), .03)
    normals = np.tile([0., 0., 1.], (3,1))
    _hair_light(spec, axes, normals, np.full(3, .45), 'studio')
    np.testing.assert_array_equal(spec[2], [.03]*3)
    assert np.isfinite(spec).all() and not np.allclose(spec[0], spec[1])

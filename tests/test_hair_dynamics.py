import numpy as np
import pytest

from img_sculptor.anatomy.hair_dynamics import deform_tail_vertices, simulate_guides
from img_sculptor.anatomy.head import _groom


def test_fixed_roots_and_length_under_gravity():
    guide = np.array([[[0., 0., 0.], [.08, 0., 0.], [.16, 0., 0.], [.24, 0., 0.]]])
    positions = simulate_guides(guide, np.zeros((75, 3)), 1/60)
    np.testing.assert_array_equal(positions[:, 0, 0], 0.)
    assert positions[-1, 0, -1, 1] < -.1
    lengths = np.linalg.norm(np.diff(positions, axis=2), axis=3)
    np.testing.assert_allclose(lengths, .08, atol=.002)
    assert np.isfinite(positions).all()


def test_accelerating_root_causes_tip_lag_and_is_deterministic():
    guide = np.array([[[0., 0., 0.], [0., -.06, 0.], [0., -.12, 0.], [0., -.18, 0.]]])
    offsets = np.zeros((21, 3))
    offsets[1:, 0] = np.linspace(.005, .1, 20)
    out = simulate_guides(guide, offsets, 1/60, gravity=(0., 0., 0.))
    np.testing.assert_allclose(out[:, 0, 0], offsets)
    assert out[8, 0, -1, 0] < offsets[8, 0] - .003
    np.testing.assert_array_equal(out, simulate_guides(guide, offsets, 1/60, gravity=(0., 0., 0.)))


def test_tail_mapping_preserves_rest_and_interpolates_motion():
    rest = np.array([[0., 0., 0.], [0., -.1, 0.], [0., -.2, 0.]])
    posed = rest.copy()
    posed[1:, 0] = [.02, .04]
    vertices = np.array([[.01, -.05, 0.], [.02, -.15, 0.]])
    np.testing.assert_allclose(deform_tail_vertices(vertices, rest, rest), vertices)
    np.testing.assert_allclose(deform_tail_vertices(vertices, rest, posed) - vertices,
                               [[.01, 0, 0], [.03, 0, 0]])


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        simulate_guides(np.zeros((1, 2, 3)), np.zeros((2, 3)), 1/60)
    with pytest.raises(ValueError):
        simulate_guides(np.ones((1, 2, 3)), np.zeros((2, 3)), 0)
    with pytest.raises(ValueError):
        deform_tail_vertices(np.zeros((1, 3)), np.zeros((2, 3)), np.zeros((2, 3)))


def test_groom_marks_only_the_tail_for_deformation():
    parts = _groom(72, lambda points: points, 1.)
    tail = parts[1][1]
    strands = parts[-1][1]
    assert len(tail.metadata['tail_guide']) == 8
    assert tail.metadata['tail_guide'] == strands.metadata['tail_guide']
    start, end = strands.metadata['tail_vertex_range']
    assert start == (72*12 + 72*2 + 72//2)*12*4
    assert end == len(strands.vertices)
    assert 'tail_guide' not in parts[0][1].metadata

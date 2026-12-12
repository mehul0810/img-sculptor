"""Guide motion and head-proxy contact in the native groom."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from img_sculptor.anatomy.hair_dynamics import simulate_grouped_guides
from img_sculptor.anatomy.head import _groom


def test_head_contact_roots_and_independent_motion():
    # Both guides sweep through the ellipsoid without projection. Their
    # offsets differ, which also exercises simultaneous separate guide chains.
    rest = np.array([[[.055, .04, 0.], [.06, .01, 0.], [.06, -.03, 0.], [.06, -.07, 0.]],
                     [[-.055, .04, 0.], [-.06, .01, 0.], [-.06, -.03, 0.], [-.06, -.07, 0.]]])
    transforms = np.tile(np.eye(4), (48, 1, 1))
    angles = .13*np.sin(np.arange(48)/8)
    transforms[:, :3, :3] = Rotation.from_rotvec(np.column_stack((angles*0, angles*0, angles))).as_matrix()
    transforms[:, 0, 3] = .015*np.sin(np.arange(48)/8)
    before = rest.copy()
    result = simulate_grouped_guides(rest, transforms, 1/60,
                                     head_center=[0, 0, 0], head_radii=[.05, .05, .05])
    np.testing.assert_array_equal(rest, before)
    target = np.einsum('tpq,gq->tgp', transforms[:, :3, :3], rest[:, 0]) + transforms[:, None, :3, 3]
    np.testing.assert_allclose(result[:, :, 0], target)
    local = np.einsum('tgpi,tij->tgpj', result-transforms[:, None, None, :3, 3], transforms[:, :3, :3])
    assert np.min(np.linalg.norm(local[1:, :, 1:]/.051, axis=-1)) >= .999999
    displacement = local[:, :, -1]-rest[None, :, -1]
    assert np.max(np.linalg.norm(displacement[:, 0]-displacement[:, 1], axis=1)) > .001
    assert np.isfinite(result).all()
    relative_length = np.linalg.norm(np.diff(result, axis=2), axis=-1)
    original_length = np.linalg.norm(np.diff(rest, axis=1), axis=-1)
    assert np.max(np.abs(relative_length[1:]-original_length)) < .008


def test_guides_reject_nonrigid_and_nonfinite_inputs():
    rest = np.array([[[.06, 0, 0], [.08, 0, 0]]])
    matrix = np.tile(np.eye(4), (2, 1, 1))
    matrix[1, 0, 0] = 2
    with pytest.raises(ValueError, match='rigid'):
        simulate_grouped_guides(rest, matrix, 1/60, head_center=[0]*3, head_radii=[.05]*3)
    matrix[1, 0, 0] = 1
    with pytest.raises(ValueError):
        simulate_grouped_guides(rest, matrix, float('nan'), head_center=[0]*3, head_radii=[.05]*3)


def test_strand_count_and_tail_mapping_are_bounded():
    steps = 96
    _, core, _, fibers = _groom(steps, lambda points: points, 1.)
    first, end = fibers[1].metadata['tail_vertex_range']
    assert (end-first)//96 == 144
    assert fibers[1].metadata['tail_guide'] == core[1].metadata['tail_guide']
    assert fibers[1].is_watertight


def test_individual_strands_separate_and_keep_roots_attached():
    t = np.arange(6)*-.02
    rest = np.zeros((3, 6, 3))
    rest[:, :, 1] = t
    rest[0, :, 0] = .04  # the core is excluded from strand contacts
    rest[1, :, 0] = -.0002
    rest[2, :, 0] = .0002
    transforms = np.repeat(np.eye(4)[None], 12, axis=0)
    stats = {}
    output = simulate_grouped_guides(rest, transforms, 1/60,
                                     head_center=[1, 1, 1], head_radii=[.05]*3,
                                     gravity=[0, 0, 0], fiber_radius=.00045,
                                     contact_stats=stats)
    np.testing.assert_array_equal(output[:, :, 0], np.repeat(rest[None, :, 0], len(output), axis=0))
    assert stats['projected_pairs'] > 0
    assert np.median(np.linalg.norm(output[-1, 1, 1:]-output[-1, 2, 1:], axis=-1)) > .00075
    np.testing.assert_allclose(np.linalg.norm(np.diff(output[-1], axis=1), axis=-1), .02, atol=.0005)
    np.testing.assert_allclose(output[:, 0], np.repeat(rest[None, 0], len(output), axis=0))
    with pytest.raises(ValueError):
        simulate_grouped_guides(rest, transforms, 1/60, head_center=[1]*3,
                                head_radii=[.05]*3, fiber_radius=-1)


def test_tail_fibers_are_densely_sampled_with_smooth_bends():
    """The remeshed ponytail avoids most abrupt corners along its length."""
    _, core, _, fibers = _groom(96, lambda points: points, 1.)
    first, end = fibers[1].metadata['tail_vertex_range']
    paths = fibers[1].vertices[first:end].reshape(-1, 24, 4, 3).mean(axis=2)
    tangent = np.diff(paths, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-9)
    angle = np.degrees(np.arccos(np.clip(np.sum(tangent[:, 1:]*tangent[:, :-1], axis=2), -1, 1)))
    assert np.percentile(angle, 99) < 35
    assert angle.max() < 100
    # The underlayer follows a separate high resolution path too.
    assert len(core[1].vertices) == 25*24+2

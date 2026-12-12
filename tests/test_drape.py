import numpy as np
import pytest

from img_sculptor.anatomy.drape import relax_tube


def tube():
    angle = np.linspace(0, 2*np.pi, 32, endpoint=False)
    t = np.linspace(0, 1, 25)
    return np.stack(np.broadcast_arrays(
        .14*np.cos(angle)[None, :] + .08*t[:, None],
        .6 - .42*t[:, None] + .14*np.sin(angle)[None, :],
        .08*np.sin(angle)[None, :],
    ), axis=-1)


def test_relaxation_keeps_attachments_and_respects_proxy():
    original = tube()
    baseline = original.copy()
    pinned = np.zeros(len(original), dtype=bool)
    pinned[:2] = True
    result = relax_tube(original, pinned, inset=.001, max_displacement=.012,
                        gravity=.0004, steps=30)
    assert np.array_equal(original, baseline)
    assert np.array_equal(result[pinned], original[pinned])
    assert np.linalg.norm(result-original, axis=-1).max() <= .01200001
    assert np.mean(result[~pinned, :, 1]-original[~pinned, :, 1]) < -.001
    radial = original-original.mean(axis=1, keepdims=True)
    radius = np.linalg.norm(radial, axis=2, keepdims=True)
    contact = ((result-original.mean(axis=1, keepdims=True))*radial/
               np.maximum(radius, 1e-10)).sum(axis=2)
    assert np.min(contact-(radius[..., 0]-.001)) >= -1e-8
    assert np.isfinite(result).all()


def test_zero_gravity_keeps_rest_shape_and_rejects_bad_input():
    original = tube()
    pins = np.zeros(len(original), dtype=bool)
    np.testing.assert_allclose(relax_tube(original, pins, inset=.01,
                                           max_displacement=.02, gravity=0), original)
    with pytest.raises(ValueError):
        relax_tube(original, [True], inset=.01, max_displacement=.02)
    with pytest.raises(ValueError):
        relax_tube(original, pins, inset=-1, max_displacement=.02)

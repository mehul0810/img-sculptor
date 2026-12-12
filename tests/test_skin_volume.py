"""Geometry-based single-scattering paths through a closed skin surface."""

import numpy as np
import trimesh

from img_sculptor.pipeline.path_tracer import _BVH, _scatter_skin


def _backlit_slab(thickness, *, occluder=False, skin=True):
    slab = trimesh.creation.box(extents=(.10, .10, thickness))
    triangles = [slab.triangles]
    if occluder:
        screen = trimesh.creation.box(extents=(2., 2., .01))
        screen.apply_translation([0, 0, -.10])
        triangles.append(screen.triangles)
    triangles = np.concatenate(triangles)
    surface = np.zeros(len(triangles), dtype=np.int16)
    if occluder:
        surface[len(slab.triangles):] = 1
    materials = [(None, None, None, 0., 0., 'face' if skin else 'other'),
                 (None, None, None, 0., 0., 'other')]
    uv = np.zeros((len(triangles), 3, 2))
    n = 4096
    p = np.tile([0., 0., thickness/2], (n, 1))
    direction = np.tile([0., 0., -1.], (n, 1))
    normal = -direction
    light = np.tile([0., 0., -1.], (n, 1))
    return _scatter_skin(p, direction, normal, light, np.array([0., 0., 1.]), 1.,
                         _BVH(triangles), triangles, uv, surface, materials,
                         np.random.default_rng(27))


def test_backlit_skin_depends_on_thickness_and_casts_external_shadows():
    thin = _backlit_slab(.003)
    thick = _backlit_slab(.02)
    shaded = _backlit_slab(.003, occluder=True)
    assert np.isfinite(thin).all() and (thin >= 0).all()
    assert np.count_nonzero(thin) > 20
    assert thin.mean() > 3*thick.mean()
    # Additional scattering eliminates almost all single-event paths at 20 mm.
    assert thick.max() < 1e-3
    assert not shaded.any()
    # Red survives the generic absorption prior farther than blue.
    assert thin[:, 0].mean() > thin[:, 1].mean() > thin[:, 2].mean()


def test_non_skin_boundary_never_transmits_skin_scattering():
    assert not _backlit_slab(.003, skin=False).any()

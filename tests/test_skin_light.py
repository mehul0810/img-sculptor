import numpy as np
import trimesh

from img_sculptor.pipeline.raster import _directional_occlusion, _shade_surface, _skin_chart, render


def test_scattering_is_limited_to_native_skin_charts():
    bounds = np.array([[0, .5, .5, 1], [.75, .25, 1, .5],
                       [.5, .5, 1, 1], [0, 0, .5, .5]])
    assert _skin_chart(bounds).tolist() == [True, True, False, False]
    assert _skin_chart(None) is None


def test_skin_scattering_is_bounded_and_warm_at_light_terminator():
    color = np.tile([.6, .45, .35], (3, 1))
    key = np.array([.45, .55, .7])
    tangent = np.array([key[1], -key[0], 0.])
    tangent /= np.linalg.norm(tangent)
    normal = np.tile(tangent, (3, 1))
    rough = np.full(3, .5)
    metal = np.zeros(3)
    plain = _shade_surface(color, normal, rough, metal)
    treated = _shade_surface(color, normal, rough, metal, np.array([True, False, True]))
    np.testing.assert_allclose(treated[1], plain[1])
    gain = (treated[0] - plain[0]) / np.where(color[0] <= .04045,
                                                    color[0] / 12.92,
                                                    ((color[0] + .055)/1.055)**2.4)
    assert gain[0] > gain[1] > gain[2] > 0
    assert np.all(np.isfinite(treated)) and np.all((treated >= 0) & (treated <= 1))


def test_preview_fits_a_wide_mesh_and_has_soft_silhouette():
    mesh = trimesh.creation.box(extents=(4., 1., .4))
    image = np.asarray(render([mesh], (205, 50, 50), 0, (160, 200)))
    red = image[:, :, 0].astype(int) - image[:, :, 1].astype(int)
    y, x = np.where(red > 25)
    assert x.min() > 0 and x.max() < 159 and y.min() > 0 and y.max() < 199
    assert np.any((red > 1) & (red < 20))


def test_directional_depth_shadow_requires_a_nearby_blocker():
    depth = np.ones((160, 160), dtype=np.float64)
    mask = np.ones_like(depth, dtype=bool)
    assert not np.any(_directional_occlusion(depth, mask, 1., 1000.))
    # Raised area is toward the camera and up-right, the direction of the key.
    depth[68:79, 81:94] = .96
    shadow = _directional_occlusion(depth, mask, 1., 1000.)
    assert shadow[80, 80] > .2
    assert shadow[67, 95] < .01
    mask[68:79, 81:94] = False
    assert not np.any(_directional_occlusion(depth, mask, 1., 1000.))


def test_portrait_supersampling_preserves_requested_dimensions():
    mesh = trimesh.creation.icosphere(subdivisions=1)
    image = render([mesh], (160, 100, 90), 0, (81, 101), portrait=True)
    assert image.size == (81, 101)


def test_skin_diffusion_respects_visible_layers_and_distance():
    from img_sculptor.pipeline.raster import _diffuse_skin

    result = np.full((32, 40, 3), .2)
    result[:, 20:,:] = .8
    depth = np.full((32,40), 4.)
    mask = np.zeros_like(depth, dtype=bool)
    mask[4:-4,4:-4] = True
    mask[14:18,18:22] = False
    original = result.copy()
    _diffuse_skin(result,mask,depth,1600.,0.)
    assert np.array_equal(result,original)
    _diffuse_skin(result,mask,depth,1600.,.9)
    assert np.array_equal(result[~mask],original[~mask])
    assert result[10,19,0] > result[10,19,2] > original[10,19,2]
    depth[:,20:] += .05
    edge = original.copy()
    _diffuse_skin(edge,mask,depth,1600.,.9)
    assert edge[10,19,0] < result[10,19,0]

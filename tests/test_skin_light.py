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


def test_portrait_diffuses_skin_without_blurring_surface_highlights(monkeypatch):
    from img_sculptor.pipeline import raster

    mesh = trimesh.creation.icosphere(subdivisions=1)
    mesh.metadata["face_material"] = True
    seen = []

    def components(color, norm, rough, metal, skin, lighting):
        assert skin is not None and np.all(skin)
        assert lighting == "studio"
        return np.full_like(color, .2), np.full_like(color, .5)

    def remove_diffuse(image, skin, depth, scale, strength, *, linear):
        assert linear
        seen.append(np.count_nonzero(skin))
        image[skin] = 0

    monkeypatch.setattr(raster, "_shade_components", components)
    monkeypatch.setattr(raster, "_diffuse_skin", remove_diffuse)
    monkeypatch.setattr(raster, "_directional_occlusion",
                        lambda camera_depth, mask, span, pixels_per_span, *args: np.zeros_like(camera_depth))
    image = np.asarray(raster.render([mesh], (255, 255, 255), 0, (81, 101), portrait=True))
    assert seen and seen[0] > 0
    # Away from edges the unblurred .5 linear highlight survives in sRGB.
    assert image[51, 40, 0] >= 175


def test_face_material_uses_its_own_texture_and_receives_skin_shading(monkeypatch):
    from PIL import Image
    from img_sculptor.pipeline import raster

    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.metadata["face_material"] = True
    uv = np.tile([.35, .35], (len(mesh.vertices), 1))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (4, 4), (225, 55, 35)),
        roughnessFactor=.5, metallicFactor=0)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    encountered = []
    original = raster._shade_components

    def record(color, norm, rough, metal, skin, lighting):
        encountered.append((color.copy(), None if skin is None else skin.copy()))
        return original(color, norm, rough, metal, skin, lighting)

    monkeypatch.setattr(raster, "_shade_components", record)
    body = trimesh.creation.icosphere(subdivisions=1)
    eyes = trimesh.creation.icosphere(subdivisions=1, radius=.05)
    eyes.apply_translation([0, -.8, 0])
    mesh.apply_translation([0, 0, .05])
    image = np.asarray(raster.render([body, eyes, mesh], (0, 0, 0), 0, (80, 100), portrait=True))
    assert any(np.all(flag) and np.mean(color[:, 0]) > 3*np.mean(color[:, 1])
               for color, flag in encountered if flag is not None)
    assert np.any(image[:, :, 0].astype(int) > image[:, :, 1].astype(int) + 30)


def test_lighting_presets_change_illumination_and_reject_unknown_preset():
    import pytest
    from img_sculptor.pipeline.raster import _shade_components

    color = np.array([[.6, .4, .3]])
    normal = np.array([[0., 0., 1.]])
    skin = np.array([True])
    samples = [_shade_components(color, normal, np.array([.5]), np.array([0.]),
                                 skin, lighting=name)
               for name in ("studio", "sun", "grazing")]
    assert not np.allclose(samples[0][0], samples[1][0])
    assert not np.allclose(samples[1][1], samples[2][1])
    assert all(np.all(np.isfinite(x)) and np.all(x >= 0) for pair in samples for x in pair)
    with pytest.raises(ValueError, match="Unknown lighting"):
        render([trimesh.creation.icosphere(subdivisions=1)], (0, 0, 0), 0, (80, 100),
               portrait=True, lighting="unknown")
    with pytest.raises(ValueError, match="requires portrait"):
        render([trimesh.creation.icosphere(subdivisions=1)], (0, 0, 0), 0, (80, 100),
               closeup=True)


def test_directional_occlusion_follows_the_light():
    depth = np.ones((160, 160), dtype=np.float64)
    mask = np.ones_like(depth, dtype=bool)
    depth[75:86, 83:94] = .95
    right = _directional_occlusion(depth, mask, 1., 1000., direction=(1., 0.), slope=.16)
    left = _directional_occlusion(depth, mask, 1., 1000., direction=(-1., 0.), slope=.16)
    assert right[80, 80] > .2
    assert left[80, 80] < .01


def test_lid_shading_stays_inside_visible_eyes():
    from img_sculptor.pipeline.raster import _lid_contact

    diffuse = np.ones((64, 96, 3), dtype=np.float32)
    gloss = np.zeros_like(diffuse)
    eyes = np.zeros(diffuse.shape[:2], dtype=bool)
    _lid_contact(diffuse, gloss, eyes, 2000)
    assert np.all(diffuse == 1) and not np.any(gloss)
    eyes[18:46, 8:88] = True
    _lid_contact(diffuse, gloss, eyes, 2000)
    assert np.all(diffuse[~eyes] == 1) and not np.any(gloss[~eyes])
    assert 0 < diffuse[18, 48, 0] < diffuse[45, 48, 0] < diffuse[32, 48, 0]
    assert gloss[45, 48, 0] > .01 and gloss[18, 48, 0] == 0


def test_skin_occlusion_shades_local_recesses_only():
    from img_sculptor.pipeline.raster import _skin_occlusion

    depth = 1. + np.indices((80, 80))[0]*.0001
    visible = np.ones_like(depth, dtype=bool)
    skin = np.zeros_like(visible)
    skin[25:55, 25:55] = True
    assert not np.any(_skin_occlusion(depth, visible, skin, 1000))
    depth[38:43, 38:43] += .004
    assert _skin_occlusion(depth, visible, skin, 1000)[40, 40] > .2
    depth[38:43, 38:43] += .08
    assert not np.any(_skin_occlusion(depth, visible, skin, 1000))
    assert not np.any(_skin_occlusion(depth, visible, ~visible, 1000))


def test_profile_preserves_energy_and_separates_scattering_distances():
    from img_sculptor.pipeline.raster import _diffuse_skin, _SKIN_PROFILE

    np.testing.assert_allclose(np.sum([w for _, w in _SKIN_PROFILE], axis=0), 1.)
    # A white pin-light has a broader red halo and a tighter blue core.
    for scale in (1800., 4500.):
        image = np.zeros((161, 161, 3))
        image[80, 80] = 1.
        depth = np.ones(image.shape[:2])
        _diffuse_skin(image, depth > 0, depth, scale, 1., linear=True)
        np.testing.assert_allclose(image.sum(axis=(0, 1)), 1., atol=1e-6)
        assert image.min() >= -1e-8 and image.max() <= 1
        y, x = np.indices(depth.shape)
        distance = ((x-80)**2 + (y-80)**2)**.5 / scale
        halo = image[distance >= .001].sum(axis=0)
        assert halo[0] > halo[1] > halo[2] >= 0
        assert image[80,80,0] < image[80,80,1] < image[80,80,2]


def test_diffusion_cannot_skip_over_a_narrow_eye_or_depth_break():
    from img_sculptor.pipeline.raster import _diffuse_skin

    for axis in (0, 1):
        for boundary in ("gap", "depth"):
            image = np.zeros((32, 40, 3), np.float32)
            mask = np.ones(image.shape[:2], dtype=bool)
            depth = np.ones(mask.shape)
            coordinate = np.indices(mask.shape)[axis]
            image[coordinate < 12] = 1.
            if boundary == "gap":
                mask[coordinate == 12] = False
            else:
                depth[coordinate >= 12] += .025
            original = image.copy()
            _diffuse_skin(image, mask, depth, 12000., 1., linear=True)
            np.testing.assert_array_equal(image, original)


def test_mouth_closeup_reaches_supersampled_camera_and_rejects_unknown_focus():
    import pytest
    mesh = trimesh.creation.icosphere(subdivisions=2)
    mouth = render([mesh], (140, 90, 68), 0, (100, 80), portrait=True, closeup="mouth")
    assert mouth.size == (100, 80)
    with pytest.raises(ValueError, match="mouth detail"):
        render([mesh], (140, 90, 68), 0, (100, 80), portrait=True, closeup="other")


def test_portrait_preset_changes_lighting_without_replacing_studio_default():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    def preview(**options):
        return np.asarray(render([mesh], (155, 115, 95), 0, (96, 120),
                                 portrait=True, **options))
    studio = preview()
    np.testing.assert_array_equal(studio, preview(lighting="studio"))
    portrait = preview(lighting="portrait")
    assert portrait.shape == studio.shape
    assert np.mean(abs(portrait.astype(float)-studio)) > 5

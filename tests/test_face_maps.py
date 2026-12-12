import numpy as np
import pytest

from img_sculptor.anatomy.face_maps import generate_face_maps
from img_sculptor.core.schemas import AnatomyGenome


def test_maps_are_deterministic_and_have_expected_channels():
    a = generate_face_maps(AnatomyGenome(), 256)
    b = generate_face_maps(AnatomyGenome(), 256)
    assert set(a) == {'albedo', 'normal', 'roughness', 'height', 'melanin', 'hemoglobin', 'pigment'}
    for name, image in a.items():
        assert image.size == (256, 256)
        assert image.mode == ('RGB' if name in ('albedo', 'normal') else 'L')
        assert np.array_equal(image, b[name])


def test_pores_and_genome_change_maps_and_keep_skin_finite():
    a = generate_face_maps(AnatomyGenome(pore_detail=0, skin_melanin=.15), 512)
    b = generate_face_maps(AnatomyGenome(pore_detail=1, skin_melanin=.85), 512)
    assert np.asarray(a['albedo']).mean() > np.asarray(b['albedo']).mean()
    assert np.asarray(b['height']).std() > np.asarray(a['height']).std()
    assert np.asarray(b['melanin']).mean() > np.asarray(a['melanin']).mean()
    assert np.asarray(b['normal'])[:,:,2].min() > 200


def test_supplied_template_affects_only_pigment_based_color():
    src = np.full((20, 24, 3), [200, 160, 140], dtype=np.uint8)
    other = np.full((20, 24, 3), [120, 110, 90], dtype=np.uint8)
    a = generate_face_maps(AnatomyGenome(), 128, pigment_source=src)
    b = generate_face_maps(AnatomyGenome(), 128, pigment_source=other)
    assert not np.array_equal(a['albedo'], b['albedo'])
    assert np.array_equal(a['normal'], b['normal'])


@pytest.mark.parametrize('size', [True, 0, 127, 8193, 512.0])
def test_rejects_unbounded_or_invalid_sizes(size):
    with pytest.raises(ValueError):
        generate_face_maps(AnatomyGenome(), size)


def test_rejects_invalid_pigment_data():
    with pytest.raises(ValueError):
        generate_face_maps(AnatomyGenome(), 128, pigment_source=np.ones((5, 5, 3)))


def test_pore_field_has_depressions_and_raised_rims():
    from img_sculptor.anatomy.face_maps import _pore_image

    height = np.asarray(_pore_image(42))
    assert np.percentile(height, 0.5) < 80
    assert np.percentile(height, 85) > 128
    assert np.array_equal(height, np.asarray(_pore_image(42)))
    assert not np.array_equal(height, np.asarray(_pore_image(43)))


def test_strip_resampling_matches_one_pass():
    from PIL import Image
    from img_sculptor.anatomy.face_maps import _noise_image, _resize_strip

    original = _noise_image(42, 64, .8)
    expected = np.asarray(original.resize((1024, 1024), Image.Resampling.BICUBIC))
    strips = np.concatenate([_resize_strip(original, 1024, i, i+128) for i in range(0, 1024, 128)])
    assert np.array_equal(strips, expected)


def test_named_template_requires_an_explicit_source():
    with pytest.raises(ValueError, match='requires a pigment source'):
        generate_face_maps(AnatomyGenome(), 128, template='unknown')
    img = np.full((4, 4, 3), 180, dtype=np.uint8)
    assert generate_face_maps(AnatomyGenome(), 128, template='custom', pigment_source=img)['albedo'].size == (128, 128)


def test_pores_affect_surface_reflectance_and_color_stays_stable():
    plain = generate_face_maps(AnatomyGenome(pore_detail=0), 512)
    detailed = generate_face_maps(AnatomyGenome(pore_detail=1), 512)
    assert not np.array_equal(plain['normal'], detailed['normal'])
    assert not np.array_equal(plain['roughness'], detailed['roughness'])
    assert np.array_equal(plain['albedo'], detailed['albedo'])
    assert np.asarray(detailed['roughness']).min() > 40


def test_skin_relief_is_seamless_across_strips_and_breaks_up_repetition():
    from img_sculptor.anatomy.face_maps import _relief_tile, _skin_relief

    tile = _relief_tile(4096)
    assert tile.shape == (512, 512)
    assert np.max(np.abs(tile)) <= 1
    for axis in (0, 1):
        edge = np.take(tile, 0, axis=axis) - np.take(tile, -1, axis=axis)
        assert np.mean(edge**2) < np.mean(np.diff(tile, axis=axis)**2)
    x = np.arange(1024, dtype=np.float32)[None, :] / 6.7
    y = np.arange(256, dtype=np.float32)[:, None] / 7.9
    phase = (80, 120)
    field = _skin_relief(tile, x, y, phase)
    strips = [_skin_relief(tile, x, sub, phase) for sub in np.split(y, 2)]
    np.testing.assert_array_equal(field, np.vstack(strips))
    assert np.abs(field[:, 512:] - field[:, :512]).mean() > .1
    assert not np.array_equal(field, _skin_relief(tile, x, y, (112, 144)))

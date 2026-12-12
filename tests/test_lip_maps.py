import numpy as np

from img_sculptor.anatomy.face_maps import _lip_fields, generate_face_maps
from img_sculptor.core.schemas import AnatomyGenome


def _sample(image, x, y):
    # The native head atlas uses 700 by 576 chart coordinates.
    a = np.asarray(image)
    row = int(y/576*(a.shape[0]-1))
    col = int((x/700+.5)*(a.shape[1]-1))
    return a[row, col]


def test_lip_masks_follow_head_chart_and_stop_outside_mouth():
    x = np.array([[0., 12., 39., 41., -41.]], dtype=np.float32)
    y = np.array([[410.], [441.], [380.], [470.]], dtype=np.float32)
    upper, lower, lines = _lip_fields(x, y, 0., 0.)
    assert upper[0, 0] > .8 and lower[1, 0] > .8
    assert upper[1, 0] < .01 and lower[0, 0] < .01
    assert np.all(upper[:, 3:] == 0) and np.all(lower[:, 3:] == 0)
    assert np.all(lines[2:] == 0)


def test_lip_regions_have_roughness_and_relief_variation():
    maps = generate_face_maps(AnatomyGenome(), 1024)
    lip_r = float(_sample(maps['roughness'], 0, 441))
    chin_r = float(_sample(maps['roughness'], 0, 480))
    assert lip_r < chin_r
    a = np.asarray(maps['height'], dtype=np.float32)
    upper = a[int(406/576*1023):int(415/576*1023), int(.46*1023):int(.54*1023)]
    assert np.std(upper) > 1


def test_skin_tone_changes_lips_without_flattening_skin():
    pale = generate_face_maps(AnatomyGenome(skin_melanin=.1), 512, seed=10)
    deep = generate_face_maps(AnatomyGenome(skin_melanin=.9), 512, seed=10)
    assert _sample(pale['albedo'], 0, 441).mean() > _sample(deep['albedo'], 0, 441).mean()
    for name in ('normal', 'roughness', 'height'):
        assert np.array_equal(pale[name], deep[name])

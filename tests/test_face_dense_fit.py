"""Skin contour cues are optional, bounded, and rejected when unreliable."""
import numpy as np

from img_sculptor.vision.face_fit import _front_contour_points
from img_sculptor.vision.face_morph import (
    _CONTOUR_POINTS, _CONTOUR_CONTROLS, _IMAGE_POINTS, _FRONT_CONTROLS,
    _projection_basis, fit_front_camera,
)


def _photo(*, grayscale=False):
    rgb = np.full((520, 240, 3), 255, np.uint8)
    mask = np.zeros((520, 240), bool)
    # Four broad, contiguous skin rows. Widths narrow toward the chin.
    for y in range(10, 510):
        radius = 24 if y < 55 else 21 if y < 59 else 18 if y < 65 else 16
        mask[y, 120-radius:121+radius] = True
        rgb[y, 120-radius:121+radius] = ([140,140,140] if grayscale else [178,126,100])
    points = {'eye_left': (111,44), 'eye_right': (129,44), 'mouth': (120,63)}
    return rgb, mask, (90,10,150,510), points


def test_contour_detector_requires_four_contiguous_symmetric_skin_rows():
    rgb, mask, bbox, points = _photo()
    measured = _front_contour_points(rgb,mask,bbox,points)
    assert len(measured) == 8
    assert all(measured[x+'_left'][0] < measured[x+'_right'][0]
               for x in ('cheek_upper','cheek_lower','jaw_upper','jaw_lower'))
    flipped = _front_contour_points(np.fliplr(rgb), np.fliplr(mask),
                                    (89,10,149,510),
                                    {k:(239-x,y) for k,(x,y) in points.items()})
    for key, (x,y) in measured.items():
        swapped = key.replace('left','RIGHT').replace('right','left').replace('RIGHT','right')
        assert flipped[swapped] == (239-x,y)
    assert _front_contour_points(*_photo(grayscale=True)) == {}
    assert _front_contour_points(rgb,mask,bbox,{}) == {}
    occluded = rgb.copy()
    occluded[64:69,125:145] = [60,65,70]
    assert _front_contour_points(occluded,mask,bbox,points) == {}


def _fit_measurement():
    span = 800
    neutral, response = _projection_basis(True)
    truth = np.array([.008,.015,-.005,.025,-.012,.045,.035])
    image = (neutral+np.einsum('ijk,k->ij',response,truth))*(span/18.6)+[400,170]
    # The extraction returns integer pixel rows and is subject to pixel noise.
    image[7:, 1] = np.rint(image[7:,1])
    names = [*_IMAGE_POINTS,*_CONTOUR_POINTS]
    points = dict(zip(names,image))
    controls = dict(zip(_FRONT_CONTROLS,[0.]*len(_FRONT_CONTROLS)))
    return span, points, controls


def test_contour_points_improve_a_synthetic_fit_without_changing_absent_inputs():
    span, points, controls = _fit_measurement()
    full = fit_front_camera(points, controls, span)
    core = fit_front_camera({k:points[k] for k in _IMAGE_POINTS},controls,span)
    assert 'jaw_width' in full and 'cheek_width' in full
    assert all(np.isfinite(v) and abs(v)<=.08 for v in full.values())
    # Missing a single contour point takes the existing seven-point path.
    partial = {k:v for k,v in points.items() if k!='jaw_lower_right'}
    assert fit_front_camera(partial,controls,span)==core
    assert not np.allclose([full[k] for k in _FRONT_CONTROLS],
                           [core[k] for k in _FRONT_CONTROLS])


def test_malformed_or_occluded_contours_cannot_disturb_the_existing_fit():
    span, points, controls = _fit_measurement()
    core = fit_front_camera({k:points[k] for k in _IMAGE_POINTS},controls,span)
    for key,value in [('cheek_upper_left',(np.nan, 2)),
                      ('jaw_lower_right',(799, 220)),
                      ('jaw_lower_left',(390, 20))]:
        corrupted = {**points,key:value}
        assert fit_front_camera(corrupted,controls,span)==core
    bad_controls = {**controls, 'jaw_width':'invalid'}
    assert fit_front_camera(points,bad_controls,span) == bad_controls

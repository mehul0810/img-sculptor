"""Regression tests for the bounded face basis and side-profile cue."""
import numpy as np
from PIL import Image, ImageOps

from img_sculptor.vision.face_fit import _side_chin, estimate_face_offsets, bounded_offsets
from img_sculptor.vision.face_morph import _NAMES, _response, fit_projected_landmarks


def _profile(chin_x=167, *, noisy=True):
    height, width = 520, 240
    y0, y1 = 10, 510
    mask = np.zeros((height, width), bool)
    rgb = np.full((height, width, 3), 255, np.uint8)
    rng = np.random.default_rng(47)
    for y in range(y0, y1+1):
        f = (y-y0)/(y1-y0)
        right = 166
        if .077 <= f <= .094:
            right = 172
        if .112 <= f <= .13:
            right = chin_x
        if f > .15:
            right = 194
        if .78 < f < .91:
            right = 155
        if .91 <= f < 1:
            right = 194
        mask[y,100:right+1] = True
        rgb[y,100:right+1] = (173,125,104)
    if noisy:
        noise = rng.normal(0, 6, rgb.shape)
        rgb = np.where(mask[...,None], np.clip(rgb.astype(float)+noise,0,255), rgb).astype(np.uint8)
    return rgb, mask, (100,y0,194,y1)


def test_side_chin_tracks_profile_and_rejects_flat_or_ambiguous_images():
    retruded = _side_chin(*_profile(165))
    prominent = _side_chin(*_profile(169))
    assert retruded['chin_depth'] < prominent['chin_depth']
    assert _side_chin(*_profile(165,noisy=False)) == {}
    rgb, mask, bbox = _profile()
    flipped = _side_chin(np.fliplr(rgb), np.fliplr(mask),
                         (rgb.shape[1]-1-bbox[2],bbox[1],rgb.shape[1]-1-bbox[0],bbox[3]))
    assert flipped == _side_chin(rgb, mask, bbox)
    assert _side_chin(rgb[:275],mask[:275],(0,0,100,200)) == {}


def test_joint_fit_reduces_cross_coupling_without_inventing_cues():
    observations = {'eye_spacing': .03, 'nose_width': -.02,
                    'jaw_width': -.01, 'mouth_width': .05}
    actual = fit_projected_landmarks(observations)
    assert set(actual) == set(observations)
    ids = np.array([_NAMES.index(n) for n in observations])
    a = _response()[np.ix_(ids,ids)]
    a = a/np.diag(a)[:,None]
    target = np.array(list(observations.values()))
    fitted = np.array([actual[k] for k in observations])
    assert np.linalg.norm(a@fitted-target) < np.linalg.norm(a@target-target)
    assert fit_projected_landmarks({}) == {}
    assert bounded_offsets({'chin_depth':float('nan'),'cheek_width':.8}) == {'cheek_width':.07}


def test_new_shape_controls_move_only_their_own_neighborhood():
    from img_sculptor.anatomy.head import _shape
    from img_sculptor.anatomy.proportions import compute_landmarks
    from img_sculptor.core.schemas import AnatomyGenome
    genome = AnatomyGenome()
    landmarks = compute_landmarks(genome)
    points = np.array([[.45,7.05,1.3],[0.,6.36,1.5],[.31,7.28,1.4]])
    base = _shape(points,landmarks,genome,{})
    changed = _shape(points,landmarks,genome,{'cheek_width':.07,'chin_depth':-.07})
    assert changed[0,0] > base[0,0]
    assert changed[1,2] < base[1,2]
    np.testing.assert_allclose(changed[2],base[2],atol=2e-6)


def test_separate_side_image_does_not_change_front_only_controls(tmp_path):
    rgb,mask,_ = _profile()
    side=tmp_path/'side.png'
    Image.fromarray(rgb).save(side)
    mirror=tmp_path/'mirror.png'
    ImageOps.mirror(Image.fromarray(rgb)).save(mirror)
    first=estimate_face_offsets(None,side)
    assert first == estimate_face_offsets(None,mirror)
    assert 'chin_depth' in first
    assert set(first) <= {'nose_depth','chin_depth'}


def test_profile_cue_moves_landmark_toward_profile_setback():
    from img_sculptor.anatomy.head import _shape
    from img_sculptor.anatomy.proportions import compute_landmarks
    from img_sculptor.core.schemas import AnatomyGenome
    from img_sculptor.vision.face_morph import _POINTS
    rgb,mask,bbox = _profile(165)
    cue = _side_chin(rgb,mask,bbox)
    fitted = fit_projected_landmarks(cue)
    genome = AnatomyGenome()
    landmarks = compute_landmarks(genome)
    base = _shape(_POINTS,landmarks,genome,{})
    changed = _shape(_POINTS,landmarks,genome,fitted)
    baseline = (base[2,2]-base[7,2])/landmarks.total_height
    result = (changed[2,2]-changed[7,2])/landmarks.total_height
    target = (172-165)/(bbox[3]-bbox[1])
    assert abs(result-target) < abs(baseline-target)

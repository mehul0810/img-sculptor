"""Native face fitting and head topology for upright, full-body panels."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from img_sculptor.anatomy.head import build_head, paint_face
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.face_fit import estimate_face_offsets, bounded_offsets


def _panel(side=False):
    image = Image.new('RGB', (300, 550), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((125, 20, 175, 94), fill=(194, 146, 128))
    draw.rectangle((93, 94, 207, 286), fill='#6b6444')
    draw.rectangle((120, 286, 180, 520), fill='#383938')
    if side:
        draw.rectangle((175, 60, 181, 65), fill=(194, 146, 128))
        draw.rectangle((120, 498, 212, 520), fill='#453C35')
    else:
        for x in [140, 160]:
            draw.ellipse((x-2, 51, x+2, 55), fill='#28170f')
        draw.rectangle((144, 70, 156, 72), fill='#743a3b')
    return image


def test_front_and_profile_cues_are_separable_and_mirror_safe(tmp_path):
    front, side = tmp_path/'front.png', tmp_path/'side.png'
    _panel().save(front)
    _panel(True).save(side)
    offsets = estimate_face_offsets(front, side)
    assert set(offsets) == {'eye_height', 'eye_spacing', 'mouth_height', 'nose_depth'}
    assert 0 < offsets['nose_depth'] <= .066
    assert offsets['eye_spacing'] > 0
    assert estimate_face_offsets(front, None) == {k:v for k,v in offsets.items() if k != 'nose_depth'}
    ImageOps.mirror(_panel(True)).save(side)
    assert estimate_face_offsets(front, side) == offsets
    short = _panel().resize((150, 275))
    short.save(front)
    assert estimate_face_offsets(front, None) == {}
    assert estimate_face_offsets(None, None) == {}


def test_missing_landmarks_and_untrusted_offsets_leave_priors(tmp_path):
    blank = _panel()
    ImageDraw.Draw(blank).rectangle((125,20,175,94), fill=(191,142,132))
    path = tmp_path/'blank.png'
    blank.save(path)
    assert estimate_face_offsets(path, None) == {}
    assert bounded_offsets({'nose_depth': 'nan', 'eye_spacing': False, 'other': 1,
                            'eye_height': float('nan'), 'mouth_height': .6}) == {'mouth_height': .055}
    assert bounded_offsets(['eye_height']) == {}


@pytest.mark.parametrize('segments', [40, 72, 96])
def test_head_face_eyes_and_groom_share_the_same_warp(segments):
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    original, eyes = build_head(lm, genome, segments)
    fit, fitted_eyes = build_head(lm, genome, segments, {'eye_spacing': .032, 'nose_depth': .06})
    surface = fit[0][1]
    assert surface.body_count == 1 and surface.is_volume
    assert len(surface.faces) >= (34000 if segments >= 64 else 8500)
    assert surface.bounds[1,2] > original[0][1].bounds[1,2]+.003
    assert fitted_eyes.is_volume and fitted_eyes.body_count == 2
    assert np.mean(np.abs(fitted_eyes.vertices[:,0])) > np.mean(np.abs(eyes.vertices[:,0]))+.001
    for region, mesh, uv in fit:
        assert mesh.is_volume and mesh.area_faces.min() > 0, region
        assert np.isfinite(mesh.vertices).all()
        assert uv.shape == (len(mesh.vertices), 2)
        assert np.min(uv) >= 0 and np.max(uv) <= 1
    if segments >= 64:
        assert sum(mesh.body_count for region,mesh,_ in fit if region == "hair") > 150
    again, _ = build_head(lm, genome, segments)
    for prev, replay in zip(original, again, strict=True):
        assert np.array_equal(prev[1].vertices, replay[1].vertices)


def test_face_maps_are_deterministic_and_respond_to_skin_parameters():
    genome = AnatomyGenome()
    base = paint_face(genome, 256)
    replay = paint_face(genome, 256)
    deep = paint_face(AnatomyGenome(skin_melanin=.92, pore_detail=0), 256)
    assert all(np.array_equal(value,replay[key]) for key,value in base.items())
    assert base["albedo"].mean() > deep["albedo"].mean()
    assert base["normal"].std(axis=(0,1))[0] > deep["normal"].std(axis=(0,1))[0]

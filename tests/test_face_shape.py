"""Face-shape inference rejects low-confidence or asymmetric input."""
import numpy as np
from img_sculptor.anatomy.head import _shape
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.face_fit import _front_jaw_width, bounded_offsets


def _view(jaw_half, *, grayscale=False, asymmetric=False):
    h,w=520,220
    rgb=np.full((h,w,3),255,np.uint8)
    mask=np.zeros((h,w),bool)
    for y in range(10,511):
        # only the face is relevant for this test.
        extent=22 if y<60 else jaw_half
        left,right=110-extent,110+extent+(12 if asymmetric and y>=60 else 0)
        mask[y,left:right+1]=True
        rgb[y,left:right+1]=[160,120,100] if not grayscale else [140,140,140]
    return rgb,mask,(90,10,130,510)


def test_jaw_breadth_uses_distinct_contour_without_exceeding_bounds():
    landmarks={'eye_height':0.,'mouth_height':0.}
    narrow=_front_jaw_width(*_view(16),landmarks)
    wide=_front_jaw_width(*_view(19),landmarks)
    assert narrow['jaw_width'] < 0 < wide['jaw_width']
    assert bounded_offsets({'jaw_width':2}) == {}
    assert bounded_offsets({'jaw_width':.7}) == {'jaw_width':.08}
    assert bounded_offsets({'jaw_width':-.7}) == {'jaw_width':-.08}


def test_jaw_inference_rejects_flat_or_ambiguous_face():
    landmarks={'eye_height':0.,'mouth_height':0.}
    assert _front_jaw_width(*_view(22),landmarks) == {}
    assert _front_jaw_width(*_view(18,grayscale=True),landmarks) == {}
    assert _front_jaw_width(*_view(18,asymmetric=True),landmarks) == {}
    assert _front_jaw_width(*_view(18),{}) == {}


def test_face_warp_is_bounded_continuous_and_tapers_above_the_jaw():
    genome=AnatomyGenome()
    lm=compute_landmarks(genome)
    points=np.array([[.4,6.63,1.3],[.4,6.64,1.3],[.4,7.5,1.3],[0,6.63,1.3]])
    baseline=_shape(points,lm,genome,{})
    narrow=_shape(points,lm,genome,{'jaw_width':-.08})
    wide=_shape(points,lm,genome,{'jaw_width':.08})
    assert narrow[0,0] < baseline[0,0] < wide[0,0]
    assert abs((wide[1,0]-baseline[1,0])-(wide[0,0]-baseline[0,0])) < .0002
    assert abs(wide[2,0]-baseline[2,0]) < .0001
    assert narrow[3,0] == baseline[3,0] == wide[3,0]


def test_feature_widths_require_local_bilateral_evidence():
    from PIL import Image, ImageDraw, ImageFilter
    from img_sculptor.vision.face_fit import _front_feature_widths

    rng=np.random.default_rng(2)
    rgb,mask,bbox=_view(18)
    noisy=np.clip(rgb.astype(int)+rng.normal(0,4,rgb.shape),0,255).astype(np.uint8)
    image=Image.fromarray(noisy)
    draw=ImageDraw.Draw(image)
    # eye at 44, nostrils at 55 and mouth at 62
    draw.ellipse((105,54,107,56),fill=(70,40,32))
    draw.ellipse((113,54,115,56),fill=(70,40,32))
    draw.ellipse((101,61,119,63),fill=(90,45,42))
    rgb=np.asarray(image.filter(ImageFilter.GaussianBlur(.4)))
    features=_front_feature_widths(rgb,mask,bbox,{'eye_height':0.,'mouth_height':0.})
    assert 'nose_width' in features and 'mouth_width' in features
    assert set(bounded_offsets(features)) == {'nose_width','mouth_width'}
    flipped = _front_feature_widths(np.fliplr(rgb),np.fliplr(mask),
                                   (rgb.shape[1]-1-bbox[2],bbox[1],rgb.shape[1]-1-bbox[0],bbox[3]),
                                   {'eye_height':0.,'mouth_height':0.})
    assert set(flipped) == set(features)
    for key in features:
        assert abs(flipped[key]-features[key]) < .04
    assert _front_feature_widths(*_view(18),{'eye_height':0.,'mouth_height':0.}) == {}
    assert _front_feature_widths(rgb,mask,bbox,{}) == {}


def test_shape_cues_move_lips_and_nose_but_leave_eyes_and_scalp_alone():
    genome=AnatomyGenome()
    lm=compute_landmarks(genome)
    p=np.array([[.16,6.63,1.4],[.13,6.92,1.4],[.3,7.28,1.4],[.7,7.8,1.4]])
    base=_shape(p,lm,genome,{})
    mod=_shape(p,lm,genome,{'mouth_width':.08,'nose_width':.08})
    assert mod[0,0] > base[0,0] and mod[1,0] > base[1,0]
    np.testing.assert_allclose(mod[2:],base[2:],atol=1e-6)

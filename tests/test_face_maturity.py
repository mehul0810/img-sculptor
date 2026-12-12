"""Surface detail varies with age while eye attachments and topology stay stable."""
import numpy as np
import pytest

from img_sculptor.anatomy.face_maps import _facial_relief, generate_face_maps
from img_sculptor.anatomy.head import _shape, _template, lash_paths
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome


def test_curved_facial_detail_is_bounded_local_and_age_sensitive():
    x = np.array([69., 67., 41., 45., 0., 240.])
    y = np.array([265., 313., 391., 443., 427., 313.])
    young = _facial_relief(x,y,0.,np.zeros(6),np.zeros(6))
    older = _facial_relief(x,y,1.,np.zeros(6),np.zeros(6))
    assert np.all(np.isfinite(older))
    assert np.all((older>=0)&(older<1.7))
    assert np.all(older[:4]>young[:4])
    # Neither the lip center nor the distant chart edge receives this detail.
    assert older[4]<1e-8 and older[5]<1e-8


@pytest.mark.parametrize('key', ['base','smooth'])
def test_age_changes_surface_without_inverting_faces_or_moving_lash_roots(key):
    data = _template()
    template = data[key][:,:3]
    faces = data[key+'_faces']
    youth = AnatomyGenome(age_years=18)
    older = AnatomyGenome(age_years=85)
    lm = compute_landmarks(youth)
    assert lm == compute_landmarks(older)
    a = _shape(template,lm,youth,{})
    b = _shape(template,lm,older,{})
    delta = np.linalg.norm(b-a,axis=1)
    assert np.isfinite(b).all() and delta.max()<.003
    assert np.count_nonzero(delta>.00005)>30
    before = np.cross(a[faces[:,1]]-a[faces[:,0]],a[faces[:,2]]-a[faces[:,0]])
    after = np.cross(b[faces[:,1]]-b[faces[:,0]],b[faces[:,2]]-b[faces[:,0]])
    assert np.all(np.sum(before*after,axis=1)>=0)
    roots = lash_paths()[:,0,:]
    a = _shape(roots,lm,youth,{})
    b = _shape(roots,lm,older,{})
    assert np.max(np.linalg.norm(a-b,axis=1)) < .00002
    # Eye geometry itself is unchanged by age-specific surface details.
    eye = np.array([[-.308,7.284,1.40],[.308,7.284,1.40]])
    np.testing.assert_allclose(_shape(eye,lm,youth,{},eyeball=True),
                               _shape(eye,lm,older,{},eyeball=True))


def test_generated_skin_maps_change_with_age_but_remain_seeded_and_valid():
    a = generate_face_maps(AnatomyGenome(age_years=18,pore_detail=0.), 512, seed=73)
    b = generate_face_maps(AnatomyGenome(age_years=75,pore_detail=0.), 512, seed=73)
    for name in ('albedo','normal','roughness','height','melanin','hemoglobin','pigment'):
        assert a[name].size == b[name].size == (512,512)
        assert np.isfinite(np.asarray(a[name])).all()
    assert not np.array_equal(a['height'],b['height'])
    assert not np.array_equal(a['albedo'],b['albedo'])
    np.testing.assert_array_equal(a['melanin'],b['melanin'])

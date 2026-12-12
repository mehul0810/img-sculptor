"""Check shape continuity and rig bindings after local garment refinements."""
import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import parse_clothing_spec
from img_sculptor.anatomy.limbs import build_limbs
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


@pytest.mark.parametrize('pose', list(PosePreset))
@pytest.mark.parametrize('segments', [20, 36, 48])
def test_trousers_and_sleeves_stay_closed_with_localized_asymmetry(pose, segments):
    genome = AnatomyGenome(pose=pose)
    parts = build_limbs(compute_landmarks(genome), genome, parse_clothing_spec('hiker'), segments)
    trousers = parts[0][1]
    assert trousers.is_volume and trousers.body_count == 1 and trousers.euler_number == 2
    assert np.isfinite(trousers.vertices).all() and trousers.area_faces.min() > 0
    assert [name for _,name in trousers.metadata['surface_bindings']] == ['pelvis','leg_L','leg_R']
    sleeves = [mesh for region,mesh,_ in parts if region == 'jacket']
    assert len(sleeves) == 2
    assert all(sleeve.is_volume and sleeve.area_faces.min() > 0 for sleeve in sleeves)
    assert [s.metadata['binding'] for s in sleeves] == ['arm_L','arm_R']
    assert len(sleeves[0].vertices) == len(sleeves[1].vertices)
    for _, mesh, uv in parts:
        assert len(uv) == len(mesh.vertices) and np.isfinite(uv).all()
        assert np.min(uv) >= -1e-9 and np.max(uv) <= 1+1e-9
    if pose == PosePreset.A_POSE:
        # A symmetric pose should retain small differences in the fitted fabric.
        mirror = sleeves[0].vertices * [-1,1,1]
        assert np.linalg.norm(mirror-sleeves[1].vertices, axis=1).max() > .001

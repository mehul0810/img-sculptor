"""A lateral push is handled within the active support footprint."""
import numpy as np
import pytest

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.biomechanics import GRAVITY, respond_to_lateral_force
from img_sculptor.pipeline.motion import FPS, PERIOD, balanced_stride, disturbed_walk


def _rig_and_soles():
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome()))['bones']
    positions = {b['name']: b['position'] for b in bones}
    sole = np.array([[positions['ankle_'+side][0]+x, 0., z]
                     for side in ('L', 'R')
                     for x in (-.035, .035) for z in (-.065, .145)])
    return bones, sole


def test_unpushed_response_exactly_preserves_existing_walk():
    bones, sole = _rig_and_soles()
    prior, _, _ = balanced_stride(bones, sole)
    tracks, model = disturbed_walk(bones, sole, np.zeros(2*PERIOD))
    for key, values in prior.items():
        np.testing.assert_array_equal(tracks[key], np.concatenate([values, values]))
    assert np.max(abs(model['offset_m'])) == 0
    np.testing.assert_array_equal(model['pressure_m'], model['nominal_pressure_m'])


@pytest.mark.parametrize('sign', [-1, 1])
def test_lateral_push_has_causal_recovery_and_consistent_forces(sign):
    bones, sole = _rig_and_soles()
    external = np.zeros(PERIOD*3)
    external[36:39] = sign*100
    tracks, model = disturbed_walk(bones, sole, external)
    low, high = model['support_interval_m'].T
    assert np.all(model['pressure_m'] >= low)
    assert np.all(model['pressure_m'] <= high)
    assert np.max(abs(model['offset_m'][:37])) == 0
    assert sign*model['offset_m'][38] > 0
    assert np.max(abs(model['offset_m'])) > .003
    assert abs(model['offset_m'][-1]) < .001
    assert abs(model['velocity_m_s'][-1]) < .002
    assert np.max(abs(model['ik_tracking_error_m'])) < .0001
    assert len(tracks['root', 'translation']) == len(external)
    # Independent force accounting for every explicit velocity update.
    accel = np.diff(model['velocity_m_s'])*FPS
    predicted = ((GRAVITY/model['centre_height_m'])
                 *(model['offset_m'][:-1] -
                   (model['pressure_m']-model['nominal_pressure_m']))
                 + external/model['mass_kg'])
    np.testing.assert_allclose(accel, predicted, atol=1e-12)
    # The unassisted point mass moves beyond its support footprint.
    unassisted = respond_to_lateral_force(sole, model['centre_height_m'],
                                          model['mass_kg'], external, 1/FPS,
                                          count=PERIOD, feedback=False)
    assert np.max(abs(unassisted['offset_m'])) > .1


def test_excessive_push_reports_failure_instead_of_clamping_the_body():
    bones, sole = _rig_and_soles()
    force = np.zeros(PERIOD*3)
    force[36:39] = 500
    with pytest.raises(ValueError, match='exceeds'):
        disturbed_walk(bones, sole, force)


def test_invalid_support_and_disturbance_are_rejected():
    _, sole = _rig_and_soles()
    for bad_sole, bad_force in [(sole[sole[:,0]>0], [0.]),
                                (sole, [float('nan')]),
                                (sole, [])]:
        with pytest.raises(ValueError):
            respond_to_lateral_force(bad_sole, .9, 70, bad_force, 1/FPS)
    with pytest.raises(ValueError):
        respond_to_lateral_force(sole, .9, 70, [0.], float('nan'))


@pytest.mark.parametrize('sign', [-1, 1])
def test_recovery_repositions_only_the_swing_foot_and_locks_at_contact(sign):
    from img_sculptor.pipeline.biomechanics import STANCE
    from img_sculptor.pipeline.motion import joint_transforms

    bones, sole = _rig_and_soles()
    force = np.zeros(PERIOD*3)
    force[36:39] = sign*100
    tracks, model = disturbed_walk(bones, sole, force)
    offsets = model['foot_offset_m']
    assert np.max(abs(offsets[:41])) == 0
    assert .005 < sign*offsets[PERIOD, 0] <= .038
    assert np.max(abs(offsets[-1])) < .001
    matrices = np.concatenate([
        joint_transforms(bones, {k: v[i:i+PERIOD] for k, v in tracks.items()})
        for i in range(0, len(force), PERIOD)])
    for j, side in enumerate(('L', 'R')):
        bone = next(i for i,b in enumerate(bones) if b['name'] == 'ankle_'+side)
        rest = np.array(bones[bone]['position'])
        moved = matrices[:, bone, 0] @ np.r_[rest, 1.]
        np.testing.assert_allclose(moved-rest[0], offsets[:, j], atol=1e-10)
        stance = (np.arange(len(force))/PERIOD+.5*j) % 1 <= STANCE
        np.testing.assert_allclose(np.diff(moved)[stance[1:]], 0, atol=1e-10)
        alone = stance & ((np.arange(len(force))/PERIOD+.5*(1-j)) % 1 > STANCE)
        expected = moved[alone, None]+np.array([-.035, .035])
        np.testing.assert_allclose(model['support_interval_m'][alone], expected)


@pytest.mark.parametrize("sign", [-1, 1])
def test_push_during_swing_can_adjust_the_upcoming_landing(sign):
    bones, sole = _rig_and_soles()
    force = np.zeros(PERIOD+7)
    force[50:53] = sign*100
    tracks, response = disturbed_walk(bones, sole, force)
    baseline, _ = disturbed_walk(bones, sole, np.zeros_like(force))
    for key in tracks:
        np.testing.assert_array_equal(tracks[key][:51], baseline[key][:51])
    foot = response["foot_offset_m"][:, 0]
    assert sign*foot[PERIOD] > .003
    assert np.ptp(foot[PERIOD-1:]) == 0


def test_pressure_matches_prescribed_load_transfer_between_moving_feet():
    bones, sole = _rig_and_soles()
    force = np.zeros(PERIOD*3)
    force[36:39] = 100
    _, model = disturbed_walk(bones, sole, force)
    bounds = np.array([[foot.min(), foot.max()] for foot in
                       (sole[sole[:, 0] > 0, 0], sole[sole[:, 0] < 0, 0])])
    left = model['left_support_fraction']
    placed = bounds+model['foot_offset_m'][:, :, None]
    feasible = np.einsum('tf,tfb->tb', np.column_stack([left, 1-left]), placed)
    np.testing.assert_allclose(model['support_interval_m'], feasible)
    assert np.all(model['pressure_m'] >= feasible[:, 0]-1e-14)
    assert np.all(model['pressure_m'] <= feasible[:, 1]+1e-14)

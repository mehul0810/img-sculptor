"""Contact-driven balance and muscle response for the local walk."""
import numpy as np
import pytest

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.biomechanics import (
    GRAVITY, balance, forefoot_share, muscle_activation, periodic_derivative, support_fraction,
)
from img_sculptor.pipeline.motion import FPS, PERIOD, _activation, stride


def test_support_only_transfers_during_contact_and_moves_forward_while_flat():
    phase = np.arange(PERIOD)/PERIOD
    left = support_fraction(PERIOD)
    assert not np.any(left[phase > .56])
    assert np.all(left[((phase+.5) % 1) > .56] == 1.)
    toe = forefoot_share(phase)
    assert np.all(toe[phase <= .12] == 0) and np.all(toe[phase >= .37] == 1)
    assert np.all(np.diff(toe) >= 0) and np.max(np.diff(toe)) < .1


def test_pendulum_is_periodic_symmetric_and_obeys_horizontal_force():
    dt = 1/FPS
    x, acceleration, pressure, share = balance([.12, -.12], .94, PERIOD, dt)
    np.testing.assert_allclose(x, -np.roll(x, PERIOD//2), atol=1e-15)
    np.testing.assert_allclose(share, 1-np.roll(share, PERIOD//2), atol=1e-15)
    np.testing.assert_allclose(acceleration, GRAVITY/.94*(x-pressure), atol=1e-15)
    assert .025 < max(x) < .05
    assert np.all((share >= 0) & (share <= 1))
    assert share[18] == 1 and share[54] == 0
    # A narrower stance must produce proportionally less sway.
    narrow = balance([.06, -.06], .94, PERIOD, dt)[0]
    np.testing.assert_allclose(narrow, .5*x, atol=1e-15)
    # The periodic second difference is consistent with the modeled force.
    assert np.max(abs(periodic_derivative(x, dt, 2)-acceleration)) < .002


def test_activation_responds_to_contact_and_has_a_bounded_relaxation_time():
    force = np.zeros(PERIOD)
    force[10:30] = 400
    activation = muscle_activation(force, 400, 1/FPS)
    assert activation[10] > 0
    assert activation[11] > activation[10]
    assert activation[30] > 0
    assert activation[35] < activation[30]
    assert np.all((activation >= 0) & (activation <= 1))
    # Constant force reaches steady activation across the closing frame.
    np.testing.assert_allclose(muscle_activation(np.ones(PERIOD)*200, 400, 1/FPS), .5)


@pytest.mark.parametrize('height', [120, 155, 176, 193, 220])
def test_footprint_controls_sway_and_leg_activation(height):
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome(height_cm=height)))['bones']
    ankle = {bone['name']: bone['position'] for bone in bones if bone['name'].startswith('ankle_')}
    feet = np.array([[ankle['ankle_L'][0], 0, -.055], [ankle['ankle_L'][0], 0, .14],
                     [ankle['ankle_R'][0], 0, -.055], [ankle['ankle_R'][0], 0, .14]])
    tracks = stride(bones, feet)
    position = tracks['root', 'translation'][:, 0]
    x, _, _, _ = balance(feet[[0, 2], 0], next(b['position'][1] for b in bones if b['name'] == 'pelvis'), PERIOD, 1/FPS)
    np.testing.assert_allclose(position, x, atol=1e-7)
    for name in ('leg_L', 'leg_R', 'sleeve_L', 'sleeve_R'):
        a, b = _activation(name, tracks, bones, feet)
        assert len(a) == len(b) == 2*PERIOD
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert 0 <= a.min() and a.max() <= 1
        assert 0 <= b.min() and b.max() <= 1
        assert np.ptp(a) > .005 and np.ptp(b) > .005
        np.testing.assert_allclose(a[:PERIOD], a[PERIOD:])
        np.testing.assert_allclose(b[:PERIOD], b[PERIOD:])


@pytest.mark.parametrize('feet,height,count,dt', [
    ([.1, -.1], 0, PERIOD, 1/FPS),
    ([.1, -.1], .9, PERIOD, float('nan')),
    ([.1, .2], .9, PERIOD, 1/FPS),
    ([.1, float('nan')], .9, PERIOD, 1/FPS),
    ([.1, -.1], .9, 9, 1/FPS),
])
def test_invalid_balance_data_is_rejected(feet, height, count, dt):
    with pytest.raises(ValueError):
        balance(feet, height, count, dt)


def test_forefoot_lever_changes_loaded_calf_response():
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome()))['bones']
    by_name = {b['name']: np.array(b['position']) for b in bones}
    def sole(toe):
        return np.array([[by_name[f'ankle_{s}'][0], 0, by_name[f'ankle_{s}'][2]+z]
                         for s in ('L', 'R') for z in (-.055, toe)])
    normal, short = sole(.14), sole(.055)
    tracks = stride(bones, normal)
    a = _activation('leg_L', tracks, bones, normal)[1][:PERIOD]
    b = _activation('leg_L', tracks, bones, short)[1][:PERIOD]
    assert np.linalg.norm(a-b) > .2


def test_stride_rejects_missing_or_invalid_contact():
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome()))['bones']
    for invalid in (np.empty((0, 3)), [[0, 0, 0]], [[float('nan'), 0, 0]]):
        with pytest.raises(ValueError):
            stride(bones, invalid)

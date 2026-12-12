"""Sample-rate continuity for the moving tissue contact proxy."""
import numpy as np

from img_sculptor.anatomy.panel_dynamics import tissue_response


def test_smooth_muscle_drive_is_consistent_between_60_and_120_hz():
    theta = np.linspace(0, 2*np.pi, 16, endpoint=False)
    rest = np.stack(np.broadcast_arrays(.07*np.sin(theta), np.linspace(0, .4, 17)[:, None],
                                        .07*np.cos(theta)), -1)
    radial = rest-rest.mean(axis=1, keepdims=True)
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)

    def response(hz):
        t = np.arange(0, 2+1/hz/2, 1/hz)
        targets = np.broadcast_to(rest, (len(t),)+rest.shape).copy()
        rotation = np.broadcast_to(np.eye(3), targets.shape[:-1]+(3, 3))
        pressure = .0015+.0014*np.sin(2*np.pi*2.5*t)
        field = pressure[:, None, None, None]*radial[None]
        return tissue_response(rest, targets, rotation, field, .18, 1/hz)[:, 0, 0, 2]

    a, b = response(60), response(120)[::2]
    assert np.sqrt(np.mean((a-b)**2)) < .00001
    assert np.max(abs(a-b)) < .000015

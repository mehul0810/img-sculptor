"""Weak-perspective fitting uses detected points without inventing missing data."""
import numpy as np
from scipy.spatial import procrustes

from img_sculptor.anatomy.face_maps import _vessel_image
from img_sculptor.anatomy.face_identity import fit_identity
from img_sculptor.anatomy.head import _shape
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.face_fit import _front_asymmetry, estimate_face_offsets
from img_sculptor.vision.face_morph import (
    _FRONT_CONTROLS, _IMAGE_POINTS, _front_projection_basis, fit_front_camera,
)


def _projection(parameters):
    neutral, basis = _front_projection_basis()
    return neutral+np.einsum("ijk,k->ij", basis, parameters)


def test_full_point_fit_improves_projected_shape_with_unknown_pose():
    truth = np.array([.012, .018, -.012, .025, -.02])
    initial = np.array([.005, .010, -.003, .010, -.005])
    center = np.array([170., 80.])
    angle = -.03
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    observed = _projection(truth)@rotation.T*(500/18.6)*1.05 + center
    points = dict(zip(_IMAGE_POINTS, observed))
    prior = dict(zip(_FRONT_CONTROLS, initial))
    prior["nose_depth"] = .03
    fitted = fit_front_camera(points, prior, 500)
    assert fitted["nose_depth"] == prior["nose_depth"]
    expected = _projection(np.array([fitted[k] for k in _FRONT_CONTROLS]))
    assert procrustes(observed, expected)[2] < procrustes(observed, _projection(initial))[2]
    # Translation of the same photographed face must not change the estimate.
    shifted = fit_front_camera({k: v+[35, -40] for k, v in points.items()}, prior, 500)
    np.testing.assert_allclose([shifted[k] for k in _FRONT_CONTROLS],
                               [fitted[k] for k in _FRONT_CONTROLS], atol=1e-6)


def test_missing_bad_and_low_resolution_points_retain_the_input():
    controls = dict.fromkeys(_FRONT_CONTROLS, 0.)
    points = dict(zip(_IMAGE_POINTS, np.ones((7, 2))))
    points.pop("mouth_left")
    assert fit_front_camera(points, controls, 500) == controls
    assert fit_front_camera(dict.fromkeys(_IMAGE_POINTS, (1, 1)), controls, 379) == controls
    assert fit_front_camera(dict.fromkeys(_IMAGE_POINTS, (1, 1)), controls, "bad") == controls
    assert fit_front_camera(dict.fromkeys(_IMAGE_POINTS, (float("nan"), 1)), controls, 500) == controls


def test_vascular_pattern_is_local_asymmetric_and_seeded():
    a = np.asarray(_vessel_image(34))
    assert np.array_equal(a, np.asarray(_vessel_image(34)))
    assert not np.array_equal(a, np.asarray(_vessel_image(35)))
    assert not np.any(a[:630]) and not np.any(a[790:])
    assert not np.array_equal(a, a[:, ::-1])
    assert a.max() < 40


def test_eye_asymmetry_requires_independent_high_resolution_cues_and_is_roll_relative():
    # Both lines have the same camera roll. The eyes differ by two pixels
    # after that roll is removed, so their fitted adjustment is directional.
    points = {"eye_left": (400, 110), "eye_right": (440, 113),
              "mouth_left": (402, 160), "mouth_right": (442, 161),
              "corners_independent": True}
    cue = _front_asymmetry(points, 900)
    assert -.025 < cue["eye_asym"] < 0
    assert _front_asymmetry(points, 799) == {}
    assert _front_asymmetry({**points, "corners_independent": False}, 900) == {}
    equal = {**points, "eye_right": (440, 111)}
    assert _front_asymmetry(equal, 900) == {}
    mirrored = {**points, "eye_left": (560,113), "eye_right": (600,110),
                "mouth_left": (558,161), "mouth_right": (598,160)}
    assert _front_asymmetry(mirrored, 900)["eye_asym"] == -cue["eye_asym"]


def test_asymmetry_reaches_scan_prior_and_moves_both_lid_and_eye():
    cues = {"eye_spacing": .012, "eye_height": .018, "mouth_height": -.008,
            "nose_depth": .027, "eye_asym": .018}
    controls, identity = fit_identity(cues)
    assert identity is not None and controls["eye_asym"] == .018
    assert fit_identity({k:v for k,v in cues.items() if k != "nose_depth"})[1] is None
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    points = np.array([[-.308,7.284,1.40],[.308,7.284,1.40]])
    base = _shape(points, lm, genome, {}, eyeball=True)
    eyes = _shape(points, lm, genome, {"eye_asym":.018}, eyeball=True)
    skin = _shape(points, lm, genome, {"eye_asym":.018})
    neutral = _shape(points, lm, genome, {})
    np.testing.assert_allclose(eyes-base, skin-neutral, atol=1e-12)
    assert eyes[0,1] < base[0,1] and eyes[1,1] > base[1,1]


def test_absent_reference_reports_camera_status():
    diagnostics = {}
    assert estimate_face_offsets(None, None, diagnostics=diagnostics) == {}
    assert diagnostics == {"weak_perspective_fit": False, "front_points_detected": 0,
                           "eye_asymmetry_inferred": False}

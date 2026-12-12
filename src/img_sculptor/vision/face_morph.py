"""Bounded, regularized projection fitting of the native head's shape controls.

The nine control fields are hand-authored around a single neutral template.
An optional second fit uses image landmarks and a shared bounded
weak-perspective camera. A separate downstream module transfers 32 scan-derived
components to the head. None of these steps establishes identity.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares, lsq_linear


# Template-space landmarks for projected left/right widths, heights and the
# nose/chin relative depth. The same smooth fields deform all attached meshes.
_POINTS = np.array([
    [.308, 7.284, 1.40],  # eye center
    [0., 6.625, 1.59],   # center of the lips
    [0., 6.925, 1.68],   # nose tip
    [.33, 6.52, 1.36],   # lower jaw contour
    [.20, 6.625, 1.56],  # mouth corner
    [.13, 6.92, 1.62],   # nostril
    [.45, 7.05, 1.30],   # cheek contour
    [0., 6.36, 1.50],    # chin tip
], dtype=float)
_NAMES = ("eye_spacing", "eye_height", "mouth_height", "nose_depth", "jaw_width",
          "mouth_width", "nose_width", "cheek_width", "chin_depth")


@lru_cache(maxsize=1)
def neutral_profile_calibration():
    """Return the deformed neutral nose/chin separation in template units."""
    from img_sculptor.anatomy.head import _shape
    from img_sculptor.anatomy.proportions import compute_landmarks
    from img_sculptor.core.schemas import AnatomyGenome
    genome = AnatomyGenome()
    landmarks = compute_landmarks(genome)
    points = _shape(_POINTS, landmarks, genome, {})
    units_per_height = 2.065*landmarks.total_height/landmarks.head_depth
    return (points[2, 2]-points[7, 2])*2.065/landmarks.head_depth, units_per_height


def _projection(points):
    eye, lip, nose, jaw, mouth, nostril, cheek, chin = points
    return np.array([eye[0], eye[1], lip[1], nose[2], jaw[0], mouth[0], nostril[0],
                     cheek[0], chin[2]-nose[2]])


@lru_cache(maxsize=1)
def _response():
    # The projection response is measured from the actual mesh deformation,
    # including overlap between neighboring shape fields. Normalize world axes
    # to template coordinates to keep fit independent of configured height.
    from img_sculptor.anatomy.head import _shape
    from img_sculptor.anatomy.proportions import compute_landmarks
    from img_sculptor.core.schemas import AnatomyGenome
    genome = AnatomyGenome()
    landmarks = compute_landmarks(genome)
    scale = np.array([1.54/landmarks.head_width, 2.40/landmarks.head_height,
                      2.065/landmarks.head_depth])
    def project(controls):
        return _projection(_shape(_POINTS, landmarks, genome, controls)*scale)
    zero = project({})
    response = np.stack([project({name: .01})-zero for name in _NAMES], axis=1)/.01
    response.setflags(write=False)
    return response


def fit_projected_landmarks(observations):
    """Jointly fit available cues with a soft prior and bounded controls.

    A cue describes a nominal displacement with the corresponding basis field
    acting alone. The projection matrix models overlap with other fields, so the
    solver can avoid inadvertently widening a mouth while adjusting the jaw.
    Absent cues never create a control. The returned floats belong to the same
    inferred ``face_template_offsets`` object used for package replay.
    """
    from img_sculptor.vision.face_fit import _LIMITS
    if not isinstance(observations, dict):
        return {}
    names = [name for name in _NAMES if name in observations
             and type(observations[name]) in (int, float)
             and np.isfinite(observations[name])]
    if not names:
        return {}
    indices = np.array([_NAMES.index(name) for name in names])
    matrix = _response()[np.ix_(indices, indices)]
    diagonal = np.diag(matrix)
    if np.any(np.abs(diagonal) < 1e-9):
        raise ValueError("A face control has no effect on its landmark.")
    # Normalize each equation by its own primary response. The regularizer
    # penalizes movement relative to each allowable bound rather than in metres.
    jacobian = matrix/diagonal[:, None]
    desired = np.array([observations[name] for name in names])
    bounds = np.array([_LIMITS[name] for name in names])
    reg = .015
    result = lsq_linear(np.vstack((jacobian, reg*np.diag(1/bounds))),
                        np.r_[desired, np.zeros(len(names))], bounds=(-bounds, bounds),
                        method="trf", lsmr_tol="auto")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Facial landmark fitting failed.")
    return dict(zip(names, result.x.tolist()))


_IMAGE_POINTS = {
    "eye_left": (-.308, 7.284, 1.40),
    "eye_right": (.308, 7.284, 1.40),
    "mouth": (0., 6.625, 1.59),
    "mouth_left": (-.20, 6.625, 1.56),
    "mouth_right": (.20, 6.625, 1.56),
    "nostril_left": (-.13, 6.92, 1.62),
    "nostril_right": (.13, 6.92, 1.62),
}
_FRONT_CONTROLS = ("eye_spacing", "eye_height", "mouth_height", "mouth_width", "nose_width")

# Approximate lateral landmarks on the hm08 template. Their heights are
# interpolated between eye and mouth; low-confidence chromatic segmentation
# may follow shadows instead of the true skin boundary.
_CONTOUR_POINTS = {
    "cheek_upper_left": (-.750, 6.92155, .54),
    "cheek_upper_right": (.750, 6.92155, .54),
    "cheek_lower_left": (-.640, 6.78975, .67),
    "cheek_lower_right": (.640, 6.78975, .67),
    "jaw_upper_left": (-.565, 6.59205, .84),
    "jaw_upper_right": (.565, 6.59205, .84),
    "jaw_lower_left": (-.525, 6.4932, .92),
    "jaw_lower_right": (.525, 6.4932, .92),
}
_CONTOUR_CONTROLS = _FRONT_CONTROLS + ("jaw_width", "cheek_width")


@lru_cache(maxsize=1)
def _projection_basis(include_contour=False):
    """Measure front-facing landmark responses on the actual warped head."""
    from img_sculptor.anatomy.head import _shape
    from img_sculptor.anatomy.proportions import compute_landmarks
    from img_sculptor.core.schemas import AnatomyGenome
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    coords = np.asarray(list(_IMAGE_POINTS.values()) +
                        (list(_CONTOUR_POINTS.values()) if include_contour else []), dtype=float)
    conversion = np.array([1.54/lm.head_width, -2.40/lm.head_height])
    def projected(controls):
        return _shape(coords, lm, genome, controls)[:, :2]*conversion
    neutral = projected({})
    response = np.stack([(projected({key: .01})-neutral)/.01
                         for key in (_CONTOUR_CONTROLS if include_contour else _FRONT_CONTROLS)], axis=2)
    return neutral, response


def _front_projection_basis():
    """Retain the seven-feature projection for callers and benchmarks."""
    return _projection_basis(False)


def fit_front_camera(points, controls, body_span):
    """Fit a bounded weak-perspective camera and the supported frontal cues.

    Translation, roll and scale share all detected features. The initial scale
    and regularization are population priors, so these are image-plane
    corrections, not calibrated camera optics or independent likeness proof.
    Return the original controls when features or image extent are insufficient.
    """
    from img_sculptor.vision.face_fit import _LIMITS
    names = list(_IMAGE_POINTS)
    if (not isinstance(points, dict) or not all(n in points for n in names)
            or not isinstance(controls, dict)
            or type(body_span) not in (float, int) or not np.isfinite(body_span) or body_span < 380
            or any(k not in controls for k in _FRONT_CONTROLS)):
        return controls
    try:
        observed = np.array([points[n] for n in names], dtype=float)
    except (TypeError, ValueError):
        return controls
    if observed.shape != (7, 2) or not np.isfinite(observed).all():
        return controls
    extra = None
    if all(n in points for n in _CONTOUR_POINTS):
        try:
            extra = np.array([points[n] for n in _CONTOUR_POINTS], dtype=float)
        except (TypeError, ValueError):
            pass
        if extra is not None and (extra.shape != (8, 2) or not np.isfinite(extra).all()):
            extra = None
    # Accept the contour only as complete, symmetric pairs. Camera fitting is
    # public enough to be called with points that did not come from detection.
    if extra is not None:
        pairs = extra.reshape(4,2,2)
        center = observed[:2,0].mean()
        widths = pairs[:,1,0]-pairs[:,0,0]
        eye_y = observed[:2,1].mean()
        gap = observed[2,1]-eye_y
        expected_rows = eye_y+np.array([.55,.75,1.05,1.20])*gap
        if (np.any(widths < .048*body_span) or np.any(widths > .13*body_span)
                or np.any(abs(pairs.mean(axis=1)[:,0]-center)>.018*body_span)
                or np.any(abs(pairs[:,0,1]-pairs[:,1,1])>1.)
                or np.any(np.diff(pairs[:,0,1])<=0)
                or not .025*body_span <= gap <= .05*body_span
                or np.any(abs(pairs.mean(axis=1)[:,1]-expected_rows)>1.1)
                or np.any(abs(np.diff(widths))>.028*body_span)
                or widths[-1] > 1.14*widths[0]):
            extra = None
    include_contour = extra is not None
    if include_contour:
        observed = np.vstack((observed, extra))
    neutral, response = _projection_basis(include_contour)
    keys = list(_CONTOUR_CONTROLS if include_contour else _FRONT_CONTROLS)
    bounds = np.array([_LIMITS[k] for k in keys])
    try:
        prior = np.array([controls.get(k, 0.) for k in keys], dtype=float)
    except (TypeError, ValueError):
        return controls
    if not np.isfinite(prior).all() or np.any(abs(prior) > bounds):
        return controls
    # Nominal conversion from stature to the head chart comes from the
    # existing neutral template. A restricted range avoids mistaking identity
    # or expression for a camera change.
    scale = body_span/18.6
    nominal = neutral + np.einsum("ijk,k->ij", response, prior)
    origin = observed.mean(axis=0)-scale*nominal.mean(axis=0)
    x0 = np.r_[scale, 0., origin, prior]
    lower = np.r_[scale*.88, -.07, [-np.inf, -np.inf], -bounds]
    upper = np.r_[scale*1.12, .07, [np.inf, np.inf], bounds]
    # Nose and mouth corners are less reliable than eye and lip centers in
    # small full-body images. A prior on scale keeps camera and shape
    # distinguishable when only seven points are available.
    confidence = np.array([1., 1., 1., .65, .65, .50, .50]
                          + ([.25]*8 if include_contour else []))
    def residual(v):
        s, angle = v[:2]
        rot = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
        shaped = neutral + np.einsum("ijk,k->ij", response, v[4:])
        error = ((s*shaped@rot.T + v[2:4]-observed)*confidence[:, None]/.35).ravel()
        camera_prior = np.array([(s/scale-1)/.055, angle/.035])
        shape_prior = (v[4:]-prior)/bounds*2.5
        return np.r_[error, camera_prior, shape_prior]
    solved = least_squares(residual, x0, bounds=(lower, upper), loss="soft_l1",
                           f_scale=1., max_nfev=100)
    if not solved.success or not np.isfinite(solved.x).all():
        return controls
    def registered_error(shaped):
        # Independent least-squares similarity check. A bounded camera and
        # regularization can sometimes leave a worse point configuration than
        # the original controls, especially for large apparent scale changes.
        w = confidence[:, None]
        a = shaped-np.average(shaped, axis=0, weights=confidence)
        b = observed-np.average(observed, axis=0, weights=confidence)
        u, _, vt = np.linalg.svd((a*w).T@b)
        correction = np.diag([1., np.linalg.det(u@vt)])
        rotation = u@correction@vt
        z = a@rotation
        gain = np.sum(w*z*b)/max(np.sum(w*z*z), 1e-12)
        return float(np.sum(w*(gain*z-b)**2))
    candidate = neutral+np.einsum("ijk,k->ij", response, solved.x[4:])
    if registered_error(candidate) >= registered_error(nominal):
        return controls
    result = dict(controls)
    result.update(zip(keys, map(float, solved.x[4:])))
    return result

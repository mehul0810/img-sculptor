"""Fit a scan-derived shape prior while retaining the native head topology."""
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy.ndimage import map_coordinates

from img_sculptor.vision.face_morph import _NAMES, _POINTS, _projection, _response

SOURCE = "https://github.com/USC-ICT/ICT-FaceKit/tree/da5f95a607f5e6b37755b38d3385d7f2853732e5"
NOTICE = "ICT-FaceKit-LICENSE.md"
MODEL = "ict_light_32_hm08"


def license_text():
    return files("img_sculptor").joinpath("resources", NOTICE).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _modes():
    with files("img_sculptor").joinpath("resources/face_identity.npz").open("rb") as stream:
        with np.load(stream, allow_pickle=False) as data:
            modes = data["modes"].astype(float)
    if modes.shape != (32, 81, 33, 3) or not np.isfinite(modes).all():
        raise ValueError("Invalid facial shape basis")
    modes.setflags(write=False)
    return modes


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t*t*(3-2*t)


def displacement(points, field):
    """Sample the same chart on skin and attachments, fading into the skull."""
    x, y, z = points.T
    u = np.abs(x)
    influence = (_smooth((z-.54)/.53)*_smooth((.80-u)/.21)
                 *_smooth((y-6.04)/.28)*_smooth((7.91-y)/.40))
    # Translate the central orbital region together, to avoid introducing
    # different deformations across the cornea and lid margins.
    orbit = np.exp(-((u-.308)/.195)**6-((y-7.284)/.15)**6)
    coords = [(y+(7.284-y)*orbit-6.)*40, (u+(.308-u)*orbit)*40]
    offset = np.column_stack([map_coordinates(channel, coords, order=1, mode="nearest")
                              for channel in np.moveaxis(field, -1, 0)])
    offset[:, 0] *= np.sign(x)
    return offset*influence[:, None]


@lru_cache(maxsize=1)
def _projection_matrix():
    return np.stack([_projection(displacement(_POINTS, m)) for m in _modes()], axis=1)


def fit_identity(controls):
    """Estimate a regularized combination of modes from bounded landmark cues.

    Keep explicit corrections for the residual landmark displacements. Only
    the public basis and projection are cached, never the subject's solution.
    """
    from img_sculptor.vision.face_fit import bounded_offsets, _LIMITS
    cues = bounded_offsets(controls)
    keys = [key for key in _NAMES if key in cues]
    if len(keys) < 4 or not {"eye_spacing", "eye_height", "mouth_height"} <= cues.keys():
        return cues, None
    indices = np.array([_NAMES.index(k) for k in keys])
    manual = _response()[np.ix_(indices, indices)]
    target = manual @ np.array([cues[key] for key in keys])
    basis = _projection_matrix()[indices]
    # A soft zero-centered prior damps uncertain image features. The
    # displacement ceiling keeps unobserved regions close to the template.
    weights = basis.T @ np.linalg.solve(basis@basis.T + .009**2*np.eye(len(keys)), target)
    weights *= min(1., 2.8/max(np.linalg.norm(weights), 1e-9))
    field = np.einsum("i,iyxc->yxc", weights, _modes())
    scale = min(1., .078/max(np.linalg.norm(field, axis=-1).max(), 1e-9))
    residual = np.linalg.lstsq(manual, target-basis@(weights*scale), rcond=None)[0]
    result = {k: float(np.clip(v, -_LIMITS[k], _LIMITS[k])) for k,v in zip(keys, residual)}
    # Preserve independent cues that do not belong to the symmetric shape
    # basis, such as a supported left/right eye-height difference.
    result.update({k: v for k, v in cues.items() if k not in _NAMES})
    return result, field*scale

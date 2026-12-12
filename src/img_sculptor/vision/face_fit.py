"""Conservative feature estimates for upright, full-body reference panels.

These are template offsets, not face recognition or camera-calibrated depth.
Only the front and side are used. Neither a crop nor a face image is retained.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.vision.image_analyzer import _subject_mask
from img_sculptor.vision.reference_fitter import side_direction


# Offsets in template units. Limit the effect of low resolution, illumination,
# pose and edited manifests when a package is subsequently refined.
_LIMITS = {"eye_spacing": .040, "eye_height": .060, "mouth_height": .055, "nose_depth": .066}


def bounded_offsets(values):
    if not isinstance(values, dict):
        return {}
    return {key: round(max(-bound, min(bound, values[key])), 5)
            for key, bound in _LIMITS.items()
            if type(values.get(key)) in (int, float) and -1 < values[key] < 1}


def _view(path):
    if not path:
        return None
    with Image.open(validate_image_file(path)) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((1024, 1024))
        rgba = np.asarray(image.convert("RGBA"))
    mask = _subject_mask(rgba, bool(np.any(rgba[:, :, 3] < 128)))
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    if y.max()-y.min() < 380:
        return None
    return rgba[:, :, :3], mask, tuple(map(int, (x.min(), y.min(), x.max(), y.max())))


def _front_landmarks(rgb, mask, bbox):
    _, top, _, bottom = bbox
    span = bottom-top
    rows = mask[top+round(.048*span):top+round(.080*span)]
    band = [np.flatnonzero(row) for row in rows]
    if not all(len(row) > .055*span for row in band):
        return {}
    width = np.median([row[-1]-row[0]+1 for row in band])
    if not .066 < width/span < .133:
        return {}
    center = np.median([(row[-1]+row[0])*.5 for row in band])
    # Search in a small head-relative region. Require bilateral contrast,
    # similar eye height, a brighter bridge and a plausible mouth below.
    start = top+round(.057*span)
    stop = top+round(.117*span)
    gray = rgb[start:stop].astype(float) @ [0.299, 0.587, 0.114]
    smooth = gaussian_filter(gray, max(.45, span*.00087))
    cheeks = smooth[round(.023*span):round(.036*span), round(center-.23*width):round(center+.23*width)]
    mid = float(np.median(cheeks))
    if mid < 33:
        return {}
    points = []
    for sign in (-1, 1):
        left, right = sorted((round(center+sign*.11*width), round(center+sign*.273*width)))
        patch = smooth[:round(.018*span), left:right+1]
        y, x = np.unravel_index(np.argmin(patch), patch.shape)
        if (patch[y,x] > mid*.66 or np.median(patch)-patch[y,x] < .16*mid
                or smooth[y,round(center)]-patch[y,x] < mid*.18):
            return {}
        points.append((int(x+left), int(start+y)))
    (lx, ly), (rx, ry) = points
    separation = (rx-lx)/span
    if abs(ly-ry) > .006*span or not .026 <= separation <= .05:
        return {}
    eye_level = (.5*(ly+ry)-top)/span
    lip_start = round((eye_level+.029)*span)+top-start
    lip_stop = min(len(smooth), round((eye_level+.046)*span)+top-start)
    mouth = smooth[lip_start:lip_stop, round(center-.092*width):round(center+.092*width)]
    if len(mouth) < 3:
        return {}
    profile = mouth.mean(1)
    lip_row = int(np.argmin(profile))
    if np.median(profile)-profile[lip_row] < .065*mid or lip_row in (0, len(profile)-1):
        return {}
    mouth_level = (lip_start+lip_row+start-top)/span
    # Least squares with a zero-offset prior. The reference and neutral
    # projection have equal weight for uncertain vertical displacements.
    return {"eye_spacing": .65*(separation*18.6/2-.308),
            "eye_height": .50*(.068-eye_level)*18.6,
            "mouth_height": .50*(.103-mouth_level)*18.6}


def _side_relief(mask, bbox):
    direction = side_direction(mask, bbox)
    if not direction:
        return {}
    _, top, _, bottom = bbox
    span = bottom-top
    contour = []
    for row in mask[top+round(.054*span):top+round(.103*span)]:
        cols = np.flatnonzero(row[::direction])
        if len(cols) < 4:
            return {}
        contour.append(cols[-1])
    bridge = np.median(contour[:round(.011*span)])
    tip = np.percentile(contour[round(.021*span):round(.036*span)], 90)
    lip = np.median(contour[-round(.008*span):])
    relief = (tip-bridge)/span
    if .004 < relief < .023 and .002 < (tip-lip)/span < .017:
        return {"nose_depth": float(.65*(18.6*relief-.17))}
    return {}


def estimate_face_offsets(front, side):
    """Return bounded displacements for the shared template and ocular surface."""
    frontal = _view(front)
    lateral = _view(side)
    fit = _front_landmarks(*frontal) if frontal else {}
    if lateral:
        fit.update(_side_relief(*lateral[1:]))
    return bounded_offsets(fit)

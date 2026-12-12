"""Conservative feature estimates for upright, full-body reference panels.

These are uncertain template offsets. A bounded weak-perspective image-plane
fit can account for shared roll and scale. It may add skin-contour cues when
the reference contains enough separable, symmetric color evidence.
It does not recover true camera optics, depth or identity.
Only the front and side are used. Neither a crop nor a face image is retained.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, gaussian_filter

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.vision.image_analyzer import _subject_mask
from img_sculptor.vision.reference_fitter import side_direction


# Offsets in template units. Limit the effect of low resolution, illumination,
# pose and edited manifests when a package is subsequently refined.
_LIMITS = {"eye_spacing": .040, "eye_height": .060, "mouth_height": .055,
           "nose_depth": .066, "jaw_width": .08, "mouth_width": .08, "nose_width": .08,
           "cheek_width": .07, "chin_depth": .07, "eye_asym": .025}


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


def _front_landmarks(rgb, mask, bbox, *, points=None):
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
    eyes = []
    for sign in (-1, 1):
        left, right = sorted((round(center+sign*.11*width), round(center+sign*.273*width)))
        patch = smooth[:round(.018*span), left:right+1]
        y, x = np.unravel_index(np.argmin(patch), patch.shape)
        if (patch[y,x] > mid*.66 or np.median(patch)-patch[y,x] < .16*mid
                or smooth[y,round(center)]-patch[y,x] < mid*.18):
            return {}
        eyes.append((int(x+left), int(start+y)))
    (lx, ly), (rx, ry) = eyes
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
    if points is not None:
        points.update(eye_left=(lx, ly), eye_right=(rx, ry),
                      mouth=(center, lip_start+lip_row+start))
    # Least squares with a zero-offset prior. The reference and neutral
    # projection have equal weight for uncertain vertical displacements.
    return {"eye_spacing": .65*(separation*18.6/2-.308),
            "eye_height": .50*(.068-eye_level)*18.6,
            "mouth_height": .50*(.103-mouth_level)*18.6}


def _side_relief(mask, bbox, *, direction=None):
    if direction is None:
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


def _front_jaw_width(rgb, mask, bbox, landmarks):
    """Infer jaw breadth from skin-colored pixels around detected landmarks.

    Hair, ears, clothing and pose make the outer silhouette unreliable. Use
    only connected pixels near the midface, and retain the template when the
    image has too little contrast, symmetry or resolution to isolate a jaw.
    The returned adjustment is a relative scale, not an anatomical measurement.
    """
    if not all(k in landmarks for k in ("eye_height", "mouth_height")):
        return {}
    _, top, _, bottom = bbox
    span = bottom-top
    eye = .068 - landmarks["eye_height"]/9.3
    mouth = .103 - landmarks["mouth_height"]/9.3
    gap = mouth-eye
    if not .025 <= gap <= .050:
        return {}
    sample_y = int(round(top+(eye+.027)*span))
    cols = np.flatnonzero(mask[sample_y])
    if len(cols) < 24:
        return {}
    center = float((cols[0]+cols[-1])*.5)
    x = int(round(center))
    half = max(2, round(.009*span))
    pixels = rgb[max(0,sample_y-1):sample_y+2, x-half:x+half+1].reshape(-1,3).astype(float)
    if not len(pixels):
        return {}
    sample = np.median(pixels,axis=0)
    color = sample/max(float(sample.sum()),1.)
    # Very dark or low-chroma samples cannot be separated from hair or
    # common neutral backgrounds with this heuristic.
    if sample.mean() < 45 or color[0]-color[2] < .065:
        return {}

    def width_at(fraction):
        y = int(round(top+(eye+gap*fraction)*span))
        if not 0 <= y < len(rgb):
            return None
        row = rgb[y].astype(float)
        chroma = row/np.maximum(row.sum(axis=1,keepdims=True),1.)
        valid = (np.linalg.norm(chroma-color,axis=1)<.065) & mask[y]
        valid &= (row.mean(axis=1)>sample.mean()*.45) & (row.mean(axis=1)<min(248.,sample.mean()*1.65))
        valid = binary_closing(valid,structure=np.ones(5))
        if not valid[x]:
            return None
        a = x
        while a > 0 and valid[a-1]:
            a -= 1
        b = x
        while b+1 < len(valid) and valid[b+1]:
            b += 1
        if min(x-a,b-x) < .012*span or abs((x-a)-(b-x)) > .018*span:
            return None
        return (b-a+1)/span

    cheek = [width_at(f) for f in (.55,.65,.75)]
    jaw = [width_at(f) for f in (.98,1.05,1.12)]
    if any(v is None for v in cheek+jaw):
        return {}
    wide, narrow = float(np.median(cheek)),float(np.median(jaw))
    if (not .060 < narrow < .098 or not .075 < wide < .125
            or not .54 < narrow/wide < .90
            or np.ptp(jaw) > .018):
        return {}
    # Equal weighting with a neutral prior limits overfitting to lighting,
    # ethnicity, expression and photographic perspective.
    return {"jaw_width": .5*(narrow/.068-1.), "cheek_width": .35*(wide/.085-1.)}


def _side_chin(rgb, mask, bbox, *, direction=None):
    """Estimate nose-to-chin setback from a credible side silhouette.

    This is a profile cue, sensitive to expression, pose, collar and image
    resolution. Return no cue when the chin and nose cannot be distinguished.
    """
    if direction is None:
        direction = side_direction(mask, bbox)
    if not direction:
        return {}
    _, top, _, bottom = bbox
    span = bottom-top
    if span < 380:
        return {}
    def row(fraction):
        cells = np.flatnonzero(mask[top+round(fraction*span), ::direction])
        return float(cells[-1]) if len(cells) >= 4 else float('nan')
    bridge = np.array([row(f) for f in (.055, .060, .065, .070)])
    tip = np.array([row(f) for f in (.082, .086, .090)])
    chin = np.array([row(f) for f in (.116, .120, .124)])
    if not np.isfinite(np.r_[bridge,tip,chin]).all():
        return {}
    # Flat drawings and color blocks can form a plausible silhouette while
    # containing no usable chin detail. Require local surface variation.
    yy = top+round(.120*span)
    edge = int(round(chin[1]))
    xx = edge if direction > 0 else rgb.shape[1]-1-edge
    xs = np.clip(xx-direction*np.arange(2, 10), 0, rgb.shape[1]-1)
    ys = np.clip(yy+np.arange(-2, 3), 0, rgb.shape[0]-1)
    patch = rgb[np.ix_(ys, xs)].astype(float)
    if np.mean(np.std(patch, axis=(0, 1))) < 3.0:
        return {}
    if np.ptp(bridge) > .007*span or np.ptp(chin) > .007*span:
        return {}
    nose = float(np.median(tip))
    nose_above_bridge = (nose-float(np.median(bridge)))/span
    nose_above_chin = (nose-float(np.median(chin)))/span
    if not .004 < nose_above_bridge < .023 or not .005 < nose_above_chin < .021:
        return {}
    # Calibrate against the actual warped neutral template, including the
    # neck adjustment, rather than its undeformed source coordinates.
    from img_sculptor.vision.face_morph import neutral_profile_calibration
    zero_difference, units_per_height = neutral_profile_calibration()
    return {"chin_depth": float(.5*(zero_difference-units_per_height*nose_above_chin))}


def _front_feature_widths(rgb, mask, bbox, landmarks, *, points=None):
    """Estimate mouth and nostril width only from bilateral local contrast."""
    if not all(k in landmarks for k in ("eye_height", "mouth_height")):
        return {}
    _, top, _, bottom = bbox
    span = bottom-top
    eye = .068-landmarks["eye_height"]/9.3
    mouth = .103-landmarks["mouth_height"]/9.3
    if not .025 <= mouth-eye <= .050:
        return {}
    sample_y = int(round(top+(eye+.027)*span))
    cols = np.flatnonzero(mask[sample_y])
    if len(cols) < 24:
        return {}
    cx = int(round((cols[0]+cols[-1])*.5))
    gray = gaussian_filter(rgb.astype(float) @ [.299,.587,.114], max(.45,span*.0012))
    if cx < .04*span or cx+.04*span >= rgb.shape[1]:
        return {}
    # Flat color blocks and sketches do not contain enough facial evidence.
    skin = gray[top+round((eye+.014)*span):top+round((eye+.019)*span),
                cx-round(.018*span):cx+round(.018*span)]
    if skin.size < 20 or np.std(skin) < 2.0:
        return {}
    result = {}
    lower = max(0,top+round((mouth-.002)*span))
    upper = min(len(gray),top+round((mouth+.004)*span)+1)
    if upper-lower >= 2:
        profile = gray[lower:upper].min(axis=0)
        edges = [np.median(profile[cx-round(.032*span):cx-round(.027*span)]),
                 np.median(profile[cx+round(.027*span):cx+round(.032*span)])]
        outer = []
        for sign, edge in zip((-1,1),edges):
            indexes = cx+sign*np.arange(max(1,round(.004*span)),round(.024*span)+1)
            point = int(indexes[np.argmin(profile[indexes])])
            minimum = float(profile[point])
            if minimum > .83*edge or edge < 40:
                break
            cutoff = .5*(minimum+edge)
            limit = max(2, round(.03*span))
            while abs(point-cx) < limit and profile[point+sign] < cutoff:
                point += sign
            outer.append(point)
        if len(outer)==2:
            left,right=outer
            breadth=(right-left+1)/span
            if .023 < breadth < .052 and abs((cx-left)-(right-cx)) < .014*span:
                result["mouth_width"] = .5*(breadth/.036-1.)
                if points is not None:
                    points.update(mouth_left=(left, (lower+upper-1)/2),
                                  mouth_right=(right, (lower+upper-1)/2))
                    if "mouth" in points:
                        points["mouth"] = ((left+right)*.5, points["mouth"][1])
                    # At sufficiently high resolution, estimate the two
                    # corners independently. Do not infer asymmetry from
                    # the common scan row used for the width measurement.
                    if span >= 800:
                        corner_y = []
                        for point in (left, right):
                            rad = max(1, round(.0018*span))
                            patch = gray[lower:upper, point-rad:point+rad+1]
                            if patch.size == 0 or patch.shape[0] < 4:
                                break
                            response = patch.mean(axis=1)
                            if np.ptp(response) < 3:
                                break
                            index = int(np.argmin(response))
                            if index in (0,len(response)-1):
                                break
                            corner_y.append(lower+index)
                        if len(corner_y)==2:
                            points["mouth_left"] = (left, corner_y[0])
                            points["mouth_right"] = (right, corner_y[1])
                            points["corners_independent"] = True

    # Search each nostril on the same horizontal row. A brighter columella
    # between both minima makes this stricter than selecting two dark pixels.
    left = cx-np.arange(max(1,round(.002*span)),round(.013*span)+1)
    right = cx+np.arange(max(1,round(.002*span)),round(.013*span)+1)
    best = None
    for y in range(top+round((eye+.019)*span),top+round((eye+.026)*span)+1):
        row=gray[y]
        li=left[np.argmin(row[left])]
        ri=right[np.argmin(row[right])]
        bridge=float(np.max(row[li:ri+1]))
        contrast=min(bridge-row[li],bridge-row[ri])
        separation=(ri-li)/span
        if (contrast > .07*bridge and .006 <= separation <= .022
                and abs((cx-li)-(ri-cx)) < .012*span
                and (best is None or contrast>best[0])):
            best=(contrast,separation,int(li),int(ri),int(y))
    if best is not None:
        result["nose_width"] = float(.5*(best[1]/.012-1.))
        if points is not None:
            points.update(nostril_left=(best[2],best[4]), nostril_right=(best[3],best[4]))
    return result


def _front_asymmetry(points, body_span):
    """Infer a small eye-height difference relative to the mouth line.

    The mouth line supplies an approximate roll estimate. Expression and
    lighting can still bias the result. Low-resolution, incomplete or
    near-symmetric detections leave the existing anatomical prior alone.
    """
    if body_span < 800 or not points.get("corners_independent"):
        return {}
    try:
        eyes = np.array([points["eye_left"], points["eye_right"]], float)
        mouth = np.array([points["mouth_left"], points["mouth_right"]], float)
    except (TypeError, KeyError, ValueError):
        return {}
    if eyes.shape != (2,2) or mouth.shape != (2,2) or not np.isfinite([*eyes,*mouth]).all():
        return {}
    ew, mw = eyes[1,0]-eyes[0,0], mouth[1,0]-mouth[0,0]
    if ew < .025*body_span or mw < .02*body_span:
        return {}
    slope = (mouth[1,1]-mouth[0,1])/mw
    if abs(slope) > .08:
        return {}
    residual = (eyes[1,1]-eyes[0,1])-slope*ew
    if abs(residual) < 1.5 or abs(residual) > .008*body_span:
        return {}
    # Average with a zero-asymmetry prior because a full-body reference has
    # only a small number of pixels in each detected facial feature.
    adjustment = -.25*residual/(body_span/18.6)
    return {"eye_asym": float(np.clip(adjustment, -.025, .025))}


def _front_contour_points(rgb, mask, bbox, points):
    """Sample bilateral cheek and jaw boundaries where skin is distinguishable.

    Use a connected, skin-colored run, not the outer silhouette, which may
    include hair or ears. Rows are defined relative to the detected eyes and
    mouth. These are approximate correspondences on a particular head
    template, not independently verified facial landmarks.
    """
    required = ("eye_left", "eye_right", "mouth")
    if not all(n in points for n in required):
        return {}
    span = bbox[3]-bbox[1]
    if span < 380:
        return {}
    try:
        eye = np.array([points["eye_left"], points["eye_right"]], dtype=float)
        mouth = np.asarray(points["mouth"], dtype=float)
    except (TypeError, ValueError):
        return {}
    if eye.shape != (2, 2) or mouth.shape != (2,) or not np.isfinite([*eye, mouth]).all():
        return {}
    x = int(round(eye[:, 0].mean()))
    eyey = float(eye[:, 1].mean())
    gap = float(mouth[1]-eyey)
    if not .025*span <= gap <= .05*span or not (0 <= x < rgb.shape[1]):
        return {}
    reference_y = int(round(eyey+.65*gap))
    a, b = max(0, x-round(.009*span)), min(rgb.shape[1], x+round(.009*span)+1)
    sample = rgb[max(0,reference_y-1):reference_y+2, a:b].reshape(-1,3).astype(float)
    if len(sample) < 9:
        return {}
    color = np.median(sample,axis=0)
    chroma = color/max(float(color.sum()),1.)
    if color.mean() < 45 or chroma[0]-chroma[2] < .065:
        return {}
    result = {}
    widths = []
    for label, frac in (("cheek_upper", .55), ("cheek_lower", .75),
                        ("jaw_upper", 1.05), ("jaw_lower", 1.20)):
        y = int(round(eyey+frac*gap))
        if not 0 <= y < len(rgb):
            return {}
        row = rgb[y].astype(float)
        row_chroma = row/np.maximum(row.sum(axis=1,keepdims=True),1.)
        valid = (np.linalg.norm(row_chroma-chroma,axis=1) < .065) & mask[y]
        valid &= ((row.mean(axis=1) > color.mean()*.45)
                  & (row.mean(axis=1) < min(248.,color.mean()*1.65)))
        valid = binary_closing(valid,structure=np.ones(5))
        if not valid[x]:
            return {}
        left = right = x
        while left > 0 and valid[left-1]:
            left -= 1
        while right+1 < len(valid) and valid[right+1]:
            right += 1
        width = (right-left+1)/span
        if (not .048 <= width <= .13 or min(x-left,right-x) < .020*span
                or abs((x-left)-(right-x)) > .018*span):
            return {}
        widths.append(width)
        result[label+"_left"] = (left, y)
        result[label+"_right"] = (right, y)
    # Discontinuous widths usually indicate shadow, an occlusion or a garment.
    if max(abs(np.diff(widths))) > .028 or widths[-1] > widths[0]*1.14:
        return {}
    return result


def _portrait_view(path):
    """Read a centered crown-to-chin crop with clear side margins.

    Convert distances into the existing detector's nominal stature units.
    This scale is a prior. No synthetic body mask is written or scored.
    """
    from scipy.ndimage import label
    with Image.open(validate_image_file(path)) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((1536, 1536))
        rgba = np.asarray(image.convert("RGBA"))
    h, w = rgba.shape[:2]
    if min(h, w) < 192 or not .65 <= w/h <= 1.8:
        return None
    rgb = rgba[:, :, :3]
    if np.any(rgba[:, :, 3] < 128):
        mask = rgba[:, :, 3] >= 128
    else:
        sides = rgb[:, [0, -1]].reshape(-1, 3).astype(float)
        background = np.median(sides, axis=0)
        if np.percentile(np.linalg.norm(sides-background, axis=1), 90) > 25:
            return None
        mask = np.linalg.norm(rgb.astype(float)-background, axis=2) > 28
    labels, count = label(mask)
    if not count:
        return None
    mask = labels == 1+np.argmax(np.bincount(labels.ravel())[1:])
    y, x = np.nonzero(mask)
    top = int(y.min())
    height = int(y.max())-top
    if (height < max(180, .80*h) or not .48 <= np.ptp(x)/height <= 1.4
            or x.min() == 0 or x.max() == w-1):
        return None
    span = round(height/.13)
    return rgb, mask, (int(x.min()), top, int(x.max()), top+span)


def estimate_face_offsets(front, side, *, diagnostics=None, portraits=None):
    """Return bounded displacements for the shared template and ocular surface."""
    frontal = _view(front)
    lateral = _view(side)
    portraits = portraits or {}
    used = {}
    if "front" in portraits:
        crop = _portrait_view(portraits["front"])
        used["front"] = bool(crop and _front_landmarks(*crop))
        if used["front"]:
            frontal = crop
    points = {}
    fit = _front_landmarks(*frontal, points=points) if frontal else {}
    if frontal:
        fit.update(_front_jaw_width(*frontal, fit))
        fit.update(_front_feature_widths(*frontal, fit, points=points))
        points.update(_front_contour_points(*frontal, points))
    if lateral:
        fit.update(_side_relief(*lateral[1:]))
        fit.update(_side_chin(*lateral))
    if "side" in portraits:
        crop = _portrait_view(portraits["side"])
        candidates = []
        if crop:
            for sign in (-1, 1):
                profile = _side_relief(*crop[1:], direction=sign)
                if profile:
                    profile.update(_side_chin(*crop, direction=sign))
                    candidates.append(profile)
        used["side"] = len(candidates) == 1
        if used["side"]:
            fit.update(candidates[0])
    if diagnostics is not None and portraits:
        diagnostics["closeup_used"] = used
    from img_sculptor.vision.face_morph import fit_front_camera, fit_projected_landmarks
    initial = fit_projected_landmarks(bounded_offsets(fit))
    active = False
    if frontal:
        calibrated = fit_front_camera(points, initial, frontal[2][3]-frontal[2][1])
        active = calibrated is not initial
        initial = calibrated
        asymmetry = _front_asymmetry(points, frontal[2][3]-frontal[2][1])
        initial.update(asymmetry)
    else:
        asymmetry = {}
    if diagnostics is not None:
        diagnostics.update(weak_perspective_fit=active, front_points_detected=sum(
            name in points for name in ("eye_left", "eye_right", "mouth",
                                        "mouth_left", "mouth_right",
                                        "nostril_left", "nostril_right")),
                           eye_asymmetry_inferred=bool(asymmetry))
        contour_count = sum(name in points for name in (
            "cheek_upper_left", "cheek_upper_right", "cheek_lower_left", "cheek_lower_right",
            "jaw_upper_left", "jaw_upper_right", "jaw_lower_left", "jaw_lower_right"))
        if contour_count:
            diagnostics["front_contour_points_detected"] = contour_count
    return bounded_offsets(initial)

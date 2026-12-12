"""Local multi-view silhouette extraction and iterative genome fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, ReferenceAnalysis

VIEW_YAWS = {"front": 0.0, "side": 90.0, "back": 180.0, "three_quarter": 35.0}
FIT_VIEWS = ("front", "side", "back")
MASK_SIZE = (256, 320)


@dataclass
class ViewSilhouette:
    view_name: str
    mask: np.ndarray  # bool (H, W)
    width_px: int
    height_px: int
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    aspect_ratio: float


def extract_foreground_mask(image_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a foreground silhouette mask using border-background color distance."""
    p = validate_image_file(image_path)
    with Image.open(p) as img:
        img = ImageOps.exif_transpose(img)
        img.thumbnail(MASK_SIZE)
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = np.asarray(img.convert("RGBA"))
            alpha = rgba[..., 3]
            if np.any(alpha < 128):
                return rgba[..., :3], alpha >= 128
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)

    border = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    bg_median = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_median[None, None, :], axis=-1)
    border_dist = np.linalg.norm(border - bg_median[None, :], axis=-1)
    thresh = max(18.0, float(np.percentile(border_dist, 95)) + 10.0)
    mask = dist > thresh
    return rgb, mask


def compute_view_silhouette(view_name: str, image_path: str | Path) -> ViewSilhouette:
    """Compute foreground mask and bounding box metrics for a reference view."""
    _, mask = extract_foreground_mask(image_path)
    return describe_mask(view_name, mask)


def describe_mask(view_name: str, mask: np.ndarray) -> ViewSilhouette:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return ViewSilhouette(view_name, mask, w, h, (0, 0, w - 1, h - 1), w / max(1, h))
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    return ViewSilhouette(
        view_name=view_name,
        mask=mask,
        width_px=bw,
        height_px=bh,
        bbox=(x0, y0, x1, y1),
        aspect_ratio=round(bw / bh, 4),
    )


def usable_mask(view: ViewSilhouette) -> bool:
    return 0.02 < view.mask.mean() < 0.85


def side_direction(mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> int:
    """Return +1 for a right-facing profile, -1 for left, or 0 if unclear.

    The projected foot must extend noticeably further from the lower leg in
    one direction. This heuristic does not establish camera calibration.
    """
    x0, y0, x1, y1 = bbox
    if mask.ndim != 2 or y1 <= y0 or x1 <= x0:
        return 0
    height = y1-y0
    foot = mask[round(y1-.08*height):round(y1-.01*height)+1]
    calf = mask[round(y1-.20*height):round(y1-.10*height)+1]
    foot_x, calf_x = np.nonzero(foot)[1], np.nonzero(calf)[1]
    if not len(foot_x) or not len(calf_x):
        return 0
    calf_center = .5*(calf_x.min()+calf_x.max())
    projection = (foot_x.max()-calf_center) - (calf_center-foot_x.min())
    if abs(projection) < .025*height:
        return 0
    return 1 if projection > 0 else -1


def canonical_view_mask(name: str, view: ViewSilhouette) -> np.ndarray:
    """Align a side mask with the +90-degree view without changing evidence.

    When direction is ambiguous, preserve the existing +90-degree convention.
    """
    if name == "side":
        direction = side_direction(view.mask, view.bbox)
        if direction < 0:
            return np.fliplr(view.mask)
    return view.mask


def align_mask(mask: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    """Center the subject and normalize height without stretching its aspect ratio."""
    width, height = resolution
    ys, xs = np.nonzero(mask)
    canvas = Image.new("L", resolution)
    if len(ys):
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        scale = min(0.84 * height / crop.shape[0], 0.98 * width / crop.shape[1])
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        image = Image.fromarray(crop.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)
        canvas.paste(image, ((width - size[0]) // 2, (height - size[1]) // 2))
    return np.asarray(canvas) > 127


def _row_width(mask: np.ndarray, y0: int, y1: int, frac: float) -> float:
    y = int(round(y0 + frac * (y1 - y0)))
    y = max(0, min(mask.shape[0] - 1, y))
    xs = np.where(mask[y])[0]
    if len(xs) == 0:
        return 0.0
    # The span of both hands can be twice the waist width. Prefer the
    # central contiguous section when it covers the torso midline.
    breaks = np.flatnonzero(np.diff(xs) > 1) + 1
    if len(breaks):
        mid = (xs[0] + xs[-1]) / 2
        for run in np.split(xs, breaks):
            if run[0] <= mid <= run[-1]:
                return float(len(run))
    return float(xs.max() - xs.min() + 1)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two boolean silhouette masks."""
    if mask_a.shape != mask_b.shape:
        img_b = Image.fromarray((mask_b.astype(np.uint8) * 255))
        img_b = img_b.resize((mask_a.shape[1], mask_a.shape[0]), Image.Resampling.NEAREST)
        mask_b = np.asarray(img_b) > 127

    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return round(float(inter / union), 4)


def compute_face_crop_iou(ref_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    """Compute IoU specifically on the head/face crop (top 18% of each silhouette bbox)."""
    def _head_crop(m: np.ndarray) -> np.ndarray:
        ys, xs = np.where(m)
        if len(ys) == 0:
            return np.zeros((64, 64), dtype=bool)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        head_y1 = min(m.shape[0], y0 + max(8, int(round(0.18 * (y1 - y0 + 1)))))
        cx = (x0 + x1) // 2
        half_w = max(8, int(round(0.18 * (y1 - y0 + 1))))
        hx0, hx1 = max(0, cx - half_w), min(m.shape[1], cx + half_w)
        crop = m[y0:head_y1, hx0:hx1]
        img = Image.fromarray((crop.astype(np.uint8) * 255)).resize((64, 64), Image.Resampling.NEAREST)
        return np.asarray(img) > 127

    return compute_mask_iou(_head_crop(ref_mask), _head_crop(pred_mask))


def fit_genome_from_multiview(
    genome: AnatomyGenome,
    views: Dict[str, Optional[str | Path]],
) -> Tuple[AnatomyGenome, ReferenceAnalysis, Dict[str, ViewSilhouette]]:
    """Fit AnatomyGenome proportions from front/side/back reference silhouettes."""
    silhouettes: Dict[str, ViewSilhouette] = {}
    observed: Dict[str, object] = {}
    inferred: Dict[str, object] = {}
    limitations = []

    front_path = views.get("front")
    updated = genome.model_copy()

    for name in VIEW_YAWS:
        p = views.get(name)
        if p is not None:
            sil = compute_view_silhouette(name, p)
            silhouettes[name] = sil
            observed[f"{name}_bbox_aspect"] = sil.aspect_ratio
            observed[f"{name}_foreground_coverage"] = round(float(sil.mask.mean()), 4)

    if "front" in silhouettes and usable_mask(silhouettes["front"]):
        fs = silhouettes["front"]
        x0, y0, x1, y1 = fs.bbox
        w_shoulder = _row_width(fs.mask, y0, y1, 0.22)
        w_waist = _row_width(fs.mask, y0, y1, 0.40)
        w_hip = _row_width(fs.mask, y0, y1, 0.50)

        if w_hip > 5 and w_shoulder > 5:
            shr = float(np.clip(w_shoulder / w_hip, 0.90, 1.55))
            updated.shoulder_to_hip_ratio = round(shr, 3)
            observed["front_shoulder_to_hip_px_ratio"] = round(shr, 3)
        if w_hip > 5 and w_waist > 5:
            whr = float(np.clip(w_waist / w_hip, 0.60, 1.15))
            updated.body_fat = round(float(np.clip((whr - 0.65) * 0.65 + 0.08, 0.07, 0.40)), 3)
            inferred["fitted_body_fat_from_waist_hip"] = updated.body_fat

        # Detect T-pose vs A-pose from upper-body silhouette span
        if fs.aspect_ratio > 0.72:
            updated.pose = PosePreset.T_POSE
            inferred["pose_from_aspect"] = "t_pose"

    if "side" in silhouettes and usable_mask(silhouettes["side"]):
        ss = silhouettes["side"]
        x0, y0, x1, y1 = ss.bbox
        d_chest = _row_width(ss.mask, y0, y1, 0.27)
        d_waist = _row_width(ss.mask, y0, y1, 0.40)
        if d_waist > 5 and d_chest > 5:
            chest_waist_depth = d_chest / d_waist
            updated.muscle_mass = round(float(np.clip((chest_waist_depth - 0.95) * 1.4, 0.20, 0.95)), 3)
            observed["side_chest_to_waist_depth_ratio"] = round(chest_waist_depth, 3)
            inferred["fitted_muscle_mass_from_depth"] = updated.muscle_mass

    if not silhouettes:
        limitations.append("No reference views supplied; using procedural mannequin fallback priors.")
    elif "side" not in silhouettes or "back" not in silhouettes:
        limitations.append("Missing side or back reference view; depth/rear contours inferred from priors.")
    if "three_quarter" not in silhouettes:
        limitations.append("No held-out three-quarter reference supplied for cross-view silhouette IoU.")

    analysis = ReferenceAnalysis(
        has_reference_image=len(silhouettes) > 0,
        image_path=str(front_path) if front_path else None,
        observed=observed,
        inferred=inferred,
        limitations=limitations,
    )
    return updated, analysis, silhouettes


def optimize_genome_to_silhouettes(
    genome: AnatomyGenome,
    silhouettes: Dict[str, ViewSilhouette],
    build_skin_fn: Callable[[AnatomyGenome], object],
    render_mask_fn: Callable[[object, float, Tuple[int, int]], np.ndarray],
    max_iters: int = 2,
    locked_fields: Optional[set[str]] = None,
) -> AnatomyGenome:
    """Coordinate-descent silhouette optimizer using front/side/back only (holding out three_quarter)."""
    fit_views = {k: silhouettes[k] for k in FIT_VIEWS if k in silhouettes and usable_mask(silhouettes[k])}
    if not fit_views:
        return genome

    locked = locked_fields or set()
    resolution = (144, 144)
    targets = {}
    for name, view in fit_views.items():
        mask = canonical_view_mask(name, view)
        targets[name] = align_mask(mask, resolution)

    def score(g: AnatomyGenome) -> float:
        mesh = build_skin_fn(g)
        ious = []
        for name, target in targets.items():
            pred = render_mask_fn(mesh, VIEW_YAWS[name], resolution)
            ious.append(compute_mask_iou(target, align_mask(pred, resolution)))
        return float(np.mean(ious))

    best_g = genome.model_copy()
    best_s = score(best_g)

    steps = {
        "shoulder_to_hip_ratio": (0.08, 0.90, 1.55),
        "body_fat": (0.04, 0.07, 0.40),
        "muscle_mass": (0.10, 0.15, 0.95),
    }

    for _ in range(max_iters):
        improved = False
        for field, (delta, lo, hi) in steps.items():
            if field in locked:
                continue
            cur = getattr(best_g, field)
            for cand_val in (round(max(lo, cur - delta), 3), round(min(hi, cur + delta), 3)):
                if cand_val == cur:
                    continue
                cand_g = best_g.model_copy(update={field: cand_val})
                s = score(cand_g)
                if s > best_s + 0.002:
                    best_s = s
                    best_g = cand_g
                    improved = True
        if not improved:
            break

    return best_g

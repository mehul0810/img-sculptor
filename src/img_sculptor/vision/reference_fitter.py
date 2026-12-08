"""Multi-view reference silhouette, Vision landmark extraction, and iterative genome fitter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from img_sculptor.core.metal_backend import vision_analyze_image
from img_sculptor.core.provenance import validate_image_file
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, ReferenceAnalysis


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


def _row_width(mask: np.ndarray, y0: int, y1: int, frac: float) -> float:
    y = int(round(y0 + frac * (y1 - y0)))
    y = max(0, min(mask.shape[0] - 1, y))
    xs = np.where(mask[y])[0]
    if len(xs) == 0:
        return 0.0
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
    """Fit AnatomyGenome proportions from front/side/back reference silhouettes and Vision landmarks."""
    silhouettes: Dict[str, ViewSilhouette] = {}
    observed: Dict[str, object] = {}
    inferred: Dict[str, object] = {}
    limitations = []

    updated = genome.model_copy()

    for name in ("front", "side", "back", "three_quarter"):
        p = views.get(name)
        if p is not None:
            sil = compute_view_silhouette(name, p)
            silhouettes[name] = sil
            observed[f"{name}_bbox_aspect"] = sil.aspect_ratio
            observed[f"{name}_foreground_coverage"] = round(float(sil.mask.mean()), 4)

    # Optional macOS Vision landmark extraction on front view
    front_path = views.get("front")
    if front_path is not None:
        v_res = vision_analyze_image(Path(front_path))
        if v_res:
            observed["vision_face_detected"] = v_res.get("face_detected", False)
            observed["vision_body_pose_detected"] = v_res.get("body_pose_detected", False)
            joints = v_res.get("body_joints_norm", {})
            if joints:
                observed["vision_joint_count"] = len(joints)
                l_sh = joints.get("left_shoulder_1_joint")
                r_sh = joints.get("right_shoulder_1_joint")
                l_hip = joints.get("left_hip_1_joint")
                r_hip = joints.get("right_hip_1_joint")
                if l_sh and r_sh and l_hip and r_hip:
                    sh_span = abs(l_sh[0] - r_sh[0])
                    hip_span = max(1e-3, abs(l_hip[0] - r_hip[0]))
                    updated.shoulder_to_hip_ratio = round(float(np.clip(sh_span / hip_span, 0.90, 1.55)), 3)
                    observed["vision_shoulder_to_hip_ratio"] = updated.shoulder_to_hip_ratio

    if "front" in silhouettes:
        fs = silhouettes["front"]
        x0, y0, x1, y1 = fs.bbox
        w_shoulder = _row_width(fs.mask, y0, y1, 0.22)
        w_waist = _row_width(fs.mask, y0, y1, 0.40)
        w_hip = _row_width(fs.mask, y0, y1, 0.50)

        if w_hip > 5 and w_shoulder > 5 and "vision_shoulder_to_hip_ratio" not in observed:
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
            observed["inferred_pose_from_aspect"] = "t_pose"

    if "side" in silhouettes:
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
    fit_views = {k: v for k, v in silhouettes.items() if k != "three_quarter"}
    if not fit_views:
        return genome

    # Only run optimization if reference masks have non-trivial foreground coverage (< 0.85)
    if all(v.mask.mean() > 0.85 or v.mask.mean() < 0.01 for v in fit_views.values()):
        return genome

    locked = locked_fields or set()
    yaws = {"front": 0.0, "side": 90.0, "back": 180.0}

    def score(g: AnatomyGenome) -> float:
        mesh = build_skin_fn(g)
        ious = []
        for vname, vsil in fit_views.items():
            # Downsample target mask to fast 96x120 grid for optimization speed
            m_small = np.asarray(
                Image.fromarray((vsil.mask.astype(np.uint8) * 255)).resize((96, 120), Image.Resampling.NEAREST)
            ) > 127
            pred = render_mask_fn(mesh, yaws[vname], (96, 120))
            ious.append(compute_mask_iou(m_small, pred))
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

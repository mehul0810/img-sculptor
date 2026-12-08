"""Multi-view reference silhouette & proportion fitter (front, side, back, held-out 3/4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.core.schemas import AnatomyGenome, ReferenceAnalysis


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

    h, w, _ = rgb.shape
    # Sample 4 border strips to estimate background color
    border = np.concatenate([
        rgb[0, :, :],
        rgb[-1, :, :],
        rgb[:, 0, :],
        rgb[:, -1, :],
    ], axis=0)
    bg_median = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_median[None, None, :], axis=-1)
    # Adaptive threshold based on border variance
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
    """Measure horizontal silhouette width at vertical fraction `frac` (0=top, 1=bottom)."""
    y = int(round(y0 + frac * (y1 - y0)))
    y = max(0, min(mask.shape[0] - 1, y))
    xs = np.where(mask[y])[0]
    if len(xs) == 0:
        return 0.0
    return float(xs.max() - xs.min() + 1)


def fit_genome_from_multiview(
    genome: AnatomyGenome,
    views: Dict[str, Optional[str | Path]],
) -> Tuple[AnatomyGenome, ReferenceAnalysis, Dict[str, ViewSilhouette]]:
    """Fit AnatomyGenome proportions from front/side/back reference silhouettes."""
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

    if "front" in silhouettes:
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
            # Map waist-to-hip ratio to body_fat estimate
            updated.body_fat = round(float(np.clip((whr - 0.65) * 0.65 + 0.08, 0.07, 0.40)), 3)
            inferred["fitted_body_fat_from_waist_hip"] = updated.body_fat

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
        image_path=str(views.get("front")) if views.get("front") else None,
        observed=observed,
        inferred=inferred,
        limitations=limitations,
    )
    return updated, analysis, silhouettes


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two boolean silhouette masks."""
    if mask_a.shape != mask_b.shape:
        # Resize mask_b to mask_a shape via nearest-neighbor
        img_b = Image.fromarray((mask_b.astype(np.uint8) * 255))
        img_b = img_b.resize((mask_a.shape[1], mask_a.shape[0]), Image.Resampling.NEAREST)
        mask_b = np.asarray(img_b) > 127

    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return round(float(inter / union), 4)

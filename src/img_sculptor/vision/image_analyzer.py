"""Reference image analyzer with strict observed vs. inferred separation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.core.schemas import AnatomyGenome, ReferenceAnalysis


def _subject_mask(rgba: np.ndarray, has_transparency: bool) -> np.ndarray | None:
    """Find a dominant upright subject against a mostly uniform border.

    This is deliberately conservative. Complex backgrounds, cropped subjects and
    low-resolution silhouettes do not provide reliable anatomical regions.
    """
    height, width = rgba.shape[:2]
    if min(height, width) < 80:
        return None
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3]
    if has_transparency:
        mask = alpha >= 128
    else:
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(border, axis=0)
        border_dist = np.linalg.norm(border - background, axis=1)
        if np.percentile(border_dist, 90) > 25:
            return None
        mask = np.linalg.norm(rgb - background, axis=2) > max(18, np.percentile(border_dist, 95) + 10)
    labels, count = ndimage.label(mask)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == int(np.argmax(sizes))
    ys, xs = np.nonzero(mask)
    if len(ys) < 100 or not (0.02 < mask.mean() < 0.8):
        return None
    bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
    if bh < height * .45 or bh < bw * 1.2 or ys.min() == 0 or ys.max() == height - 1:
        return None
    return mask


def _region_pixels(rgb: np.ndarray, mask: np.ndarray, y_range: tuple[float, float],
                   x_range: tuple[float, float]) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    y0, x0 = int(ys.min()), int(xs.min())
    bh, bw = int(ys.max() - y0 + 1), int(xs.max() - x0 + 1)
    top, bottom = y0 + int(y_range[0] * bh), y0 + max(1, int(y_range[1] * bh))
    left, right = x0 + int(x_range[0] * bw), x0 + max(1, int(x_range[1] * bw))
    area = mask[top:bottom, left:right]
    pixels = rgb[top:bottom, left:right][area]
    # Reject regions with too little foreground to support a meaningful sample.
    if len(pixels) < 12 or len(pixels) < area.size * .20:
        return np.empty((0, 3), dtype=np.float32)
    return pixels


def _jacket_hem(rgb, mask, palette):
    """Infer a hem only when both front panels change color near the hip."""
    if "jacket_rgb" not in palette or "trouser_rgb" not in palette:
        return None
    coat = np.asarray(palette["jacket_rgb"], dtype=float)
    contrast = np.asarray(palette["trouser_rgb"]) - coat
    norm = np.linalg.norm(contrast)
    if norm < 32:
        return None
    rows, cols = np.nonzero(mask)
    height, width = np.ptp(rows)+1, np.ptp(cols)+1
    if height < 180:
        return None
    # Stay inside the torso. Ignore the zipper and the sleeves at the sides.
    y0, x0 = rows.min(), cols.min()
    top, bottom = int(.38*height), int(.55*height)
    bands = []
    for lo, hi in ((.37, .47), (.53, .63)):
        area = np.s_[y0+top:y0+bottom, x0+int(width*lo):x0+int(width*hi)]
        if mask[area].shape[1] < 3 or not np.all(mask[area].mean(axis=1) > .8):
            return None
        panel = np.median(rgb[area], axis=1)
        score = (panel-coat) @ contrast / (norm*norm)
        # Require a sustained change with a single crossing on each side.
        smooth = ndimage.median_filter(score, size=5)
        edges = np.flatnonzero(np.diff((smooth > .5).astype(int)))
        if len(edges) != 1:
            return None
        edge = int(edges[0])+1
        if edge < 5 or len(smooth)-edge < 5:
            return None
        if smooth[edge-5:edge].mean() > .30 or smooth[edge:edge+5].mean() < .70:
            return None
        bands.append((top+edge)/height)
    value = float(np.mean(bands))
    if abs(bands[0]-bands[1]) <= .018 and .42 <= value <= .51:
        return round(value, 4)
    return None


def analyze_reference_image(
    image_path: Optional[str | Path],
    genome: AnatomyGenome,
) -> tuple[ReferenceAnalysis, AnatomyGenome]:
    """Analyze a front reference locally using guarded subject-relative regions."""
    if image_path is None:
        return ReferenceAnalysis(
            has_reference_image=False,
            observed={},
            inferred={
                "source": "natural_language_prompt_and_anthropometric_priors",
                "height_cm": genome.height_cm,
                "biological_dimorphism": genome.biological_dimorphism,
            },
            limitations=["No reference image supplied; 3D anatomy derived from prompt and statistical priors."],
        ), genome

    valid_path = validate_image_file(image_path)
    with Image.open(valid_path) as img:
        img = ImageOps.exif_transpose(img)
        w, h = img.size
        img.thumbnail((512, 512))
        rgba = np.asarray(img.convert("RGBA"))
        has_transparency = bool(np.any(rgba[..., 3] < 128))
    rgb = rgba[..., :3].astype(np.float32)
    mask = _subject_mask(rgba, has_transparency)
    skin_sample = None
    hem = None
    palette: dict[str, list[int]] = {}
    if mask is not None:
        # Regions assume an upright full-body front view. Their semantic labels
        # are inferred, since the mask alone cannot recognize a face or garment.
        regions = {
            "hair_rgb": ((.006, .032), (.35, .65)),
            "jacket_rgb": ((.20, .38), (.30, .70)),
            "trouser_rgb": ((.53, .82), (.20, .80)),
            "boot_rgb": ((.94, .99), (.20, .80)),
        }
        for name, (yrange, xrange) in regions.items():
            pixels = _region_pixels(rgb, mask, yrange, xrange)
            if len(pixels):
                # At the hairline a few forehead pixels can dominate a light
                # background. Use the darker quartile for this region only.
                estimate = np.percentile(pixels, 25 if name == "hair_rgb" else 50, axis=0)
                palette[name] = np.rint(estimate).astype(int).tolist()

        hem = _jacket_hem(rgb, mask, palette)
        face = _region_pixels(rgb, mask, (.045, .12), (.37, .63))
        if len(face):
            r, g, b = face.T
            plausible = (r > 60) & (r > g) & (g > b) & ((r - b) > 12)
            if plausible.sum() >= max(12, int(len(face) * .3)):
                skin_sample = np.median(face[plausible], axis=0)

    updated = genome.model_copy()
    if skin_sample is not None:
        luminance = float(np.dot(skin_sample, [0.299, 0.587, 0.114]))
        updated.skin_melanin = round(float(np.clip(1.0 - (luminance - 45.0) / 185.0, 0.05, 0.95)), 3)
        updated.skin_undertone_warmth = round(float(np.clip((skin_sample[0] - skin_sample[2]) / 80.0, 0.1, 0.95)), 3)

    limitations = [
        "Single-view 2D image cannot directly observe rear anatomy or absolute metric scale.",
        "Hidden regions (back, occluded limbs) are reconstructed using anatomical priors.",
        "Color samples assume an upright full-body front view and can be affected by lighting, occlusion and background segmentation. Region identities and skin properties are inferred.",
    ]
    if mask is None:
        limitations.append("A sufficiently isolated full-body foreground was not detected; color priors were retained.")

    return ReferenceAnalysis(
        has_reference_image=True,
        image_path=str(valid_path),
        image_resolution=[w, h],
        observed={
            "aspect_ratio": round(w / max(1, h), 3),
            "mean_luminance": round(float(rgb.mean()), 2),
            # Report a measurement, keeping the interpretation below.
            "upper_region_sample_rgb": [round(float(c), 1) for c in skin_sample] if skin_sample is not None else None,
        },
        inferred={
            "skin_sample_found": skin_sample is not None,
            "sampled_skin_rgb": [round(float(c), 1) for c in skin_sample] if skin_sample is not None else None,
            "estimated_skin_melanin": updated.skin_melanin,
            "estimated_skin_undertone_warmth": updated.skin_undertone_warmth,
            "clothing_palette": palette,
            **({"jacket_hem_from_top": hem} if hem is not None else {}),
            "full_body_depth_and_rear_anatomy": "Inferred from anthropometric priors",
        },
        limitations=limitations,
    ), updated

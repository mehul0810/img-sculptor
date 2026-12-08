"""Reference image analyzer with strict observed vs. inferred separation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from img_sculptor.core.provenance import validate_image_file
from img_sculptor.core.schemas import AnatomyGenome, ReferenceAnalysis


def analyze_reference_image(
    image_path: Optional[str | Path],
    genome: AnatomyGenome,
) -> tuple[ReferenceAnalysis, AnatomyGenome]:
    """Analyze a reference image locally and update genome with observed cues."""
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
        rgb = img.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

    # Sample central portrait/subject region for skin-tone observation
    y0, y1 = int(h * 0.15), int(h * 0.65)
    x0, x1 = int(w * 0.30), int(w * 0.70)
    patch = arr[y0:y1, x0:x1]

    # Simple skin-chromaticity mask (R > G > B, non-extreme luminance)
    r, g_ch, b = patch[..., 0], patch[..., 1], patch[..., 2]
    skin_mask = (r > 60) & (r > g_ch) & (g_ch > b) & ((r - b) > 12)
    if np.any(skin_mask):
        sample_rgb = patch[skin_mask].mean(axis=0)
        skin_sampled = True
    else:
        sample_rgb = patch.mean(axis=(0, 1))
        skin_sampled = False

    luminance = float(0.299 * sample_rgb[0] + 0.587 * sample_rgb[1] + 0.114 * sample_rgb[2])
    estimated_melanin = float(np.clip(1.0 - (luminance - 45.0) / 185.0, 0.05, 0.95))
    warmth = float(np.clip((sample_rgb[0] - sample_rgb[2]) / 80.0, 0.1, 0.95))

    updated = genome.model_copy()
    if skin_sampled:
        updated.skin_melanin = round(estimated_melanin, 3)
        updated.skin_undertone_warmth = round(warmth, 3)

    analysis = ReferenceAnalysis(
        has_reference_image=True,
        image_path=str(valid_path),
        image_resolution=[w, h],
        observed={
            "aspect_ratio": round(w / max(1, h), 3),
            "mean_luminance": round(float(arr.mean()), 2),
            "skin_sample_found": skin_sampled,
            "sampled_skin_rgb": [round(float(c), 1) for c in sample_rgb],
        },
        inferred={
            "estimated_skin_melanin": updated.skin_melanin,
            "estimated_skin_undertone_warmth": updated.skin_undertone_warmth,
            "full_body_depth_and_rear_anatomy": "Inferred from anthropometric priors",
        },
        limitations=[
            "Single-view 2D image cannot directly observe rear anatomy or absolute metric scale.",
            "Hidden regions (back, occluded limbs) are reconstructed using anatomical priors.",
        ],
    )
    return analysis, updated

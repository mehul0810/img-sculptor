"""Deterministic + semantic prompt parser mapping text descriptions to AnatomyGenome."""

from __future__ import annotations

import re
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


def parse_prompt_to_genome(prompt: str, base: AnatomyGenome | None = None) -> AnatomyGenome:
    """Parse natural-language anatomical cues into a structured AnatomyGenome."""
    g = base.model_copy() if base is not None else AnatomyGenome()
    text = prompt.lower()

    # Height in cm (e.g. "175cm" or "175 cm")
    m_cm = re.search(r"(\d{3})\s*cm", text)
    if m_cm:
        val = float(m_cm.group(1))
        g.height_cm = max(120.0, min(220.0, val))

    # Dimorphism / gender-linked skeletal ratios
    if any(w in text for w in ("female", "woman", "girl", "she", "her")):
        g.biological_dimorphism = 0.20
        g.shoulder_to_hip_ratio = 1.06
        if not m_cm:
            g.height_cm = 166.0
    elif any(w in text for w in ("male", "man", "boy", "he", "him")):
        g.biological_dimorphism = 0.85
        g.shoulder_to_hip_ratio = 1.32
        if not m_cm:
            g.height_cm = 178.0

    # Build / physique
    if any(w in text for w in ("sprinter", "athletic", "muscular", "bodybuilder", "ripped", "defined")):
        g.muscle_mass = 0.82 if "bodybuilder" in text else 0.72
        g.muscle_definition = 0.85
        g.body_fat = 0.11
    elif any(w in text for w in ("slender", "lean", "slim", "thin")):
        g.muscle_mass = 0.35
        g.muscle_definition = 0.45
        g.body_fat = 0.13
    elif any(w in text for w in ("heavy", "stocky", "curvy", "plus")):
        g.muscle_mass = 0.50
        g.muscle_definition = 0.25
        g.body_fat = 0.30

    # Age
    if any(w in text for w in ("elderly", "old", "aged", "senior", "sage")):
        g.age_years = 68.0
    elif any(w in text for w in ("middle-aged", "mature", "40s", "50s")):
        g.age_years = 46.0
    elif any(w in text for w in ("young", "youthful", "20s")):
        g.age_years = 24.0

    # Skin pigmentation
    if any(w in text for w in ("pale", "fair", "porcelain")):
        g.skin_melanin = 0.12
    elif any(w in text for w in ("olive", "tan", "mediterranean", "warm")):
        g.skin_melanin = 0.38
        g.skin_undertone_warmth = 0.68
    elif any(w in text for w in ("brown", "caramel", "bronze")):
        g.skin_melanin = 0.62
    elif any(w in text for w in ("deep", "dark", "ebony")):
        g.skin_melanin = 0.86

    # Eye hue
    for hue in ("blue", "green", "hazel", "brown", "amber", "grey"):
        if hue in text:
            g.iris_hue = hue
            break

    # Pose
    if "t-pose" in text or "t pose" in text:
        g.pose = PosePreset.T_POSE
    elif "contrapposto" in text:
        g.pose = PosePreset.CONTRAPPOSTO
    elif "athletic" in text or "action" in text or "sprint" in text:
        g.pose = PosePreset.ATHLETIC

    return g

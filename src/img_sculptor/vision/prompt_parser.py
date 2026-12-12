"""Deterministic + semantic prompt parser mapping text descriptions to AnatomyGenome."""

from __future__ import annotations

import re
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


def parse_prompt_to_genome(prompt: str, base: AnatomyGenome | None = None) -> AnatomyGenome:
    """Parse natural-language anatomical cues into a structured AnatomyGenome."""
    g = base.model_copy() if base is not None else AnatomyGenome()
    text = prompt.lower()
    words = set(re.findall(r"\b[a-z0-9]+\b", text))

    # Height in cm (e.g. "175cm" or "175 cm")
    m_cm = re.search(r"(\d{3})\s*cm", text)
    if m_cm:
        val = float(m_cm.group(1))
        g.height_cm = max(120.0, min(220.0, val))

    # Dimorphism / gender-linked skeletal ratios
    if words.intersection(("female", "woman", "she", "her")):
        g.biological_dimorphism = 0.20
        g.shoulder_to_hip_ratio = 1.06
        if not m_cm:
            g.height_cm = 166.0
    elif words.intersection(("male", "man", "he", "him")):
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
    age = re.search(r"\b(\d{2})\s*(?:-\s*|\s+)?years?(?:[\s-]+old)?\b", text)
    if age:
        g.age_years = min(85.0, max(18.0, float(age.group(1))))
    elif words.intersection(("elderly", "senior")):
        g.age_years = 68.0
    elif any(w in text for w in ("middle-aged", "mature", "40s", "50s")):
        g.age_years = 46.0
    elif any(w in text for w in ("young", "youthful", "20s")):
        g.age_years = 24.0

    # Attribute color adjectives to their subject before parsing skin pigmentation.
    complexion = re.sub(r"\b(?:olive|brown|dark|tan|warm|deep|pale|fair)\s+(?:hiking\s+)?"
                         r"(?:jacket|coat|shirt|outfit|pants|trousers|hair|eyes?|boots|shoes)\b", "", text)
    # Skin pigmentation
    if any(w in complexion for w in ("pale", "fair", "porcelain")):
        g.skin_melanin = 0.12
    elif any(w in complexion for w in ("olive", "tan", "mediterranean", "warm")):
        g.skin_melanin = 0.38
        g.skin_undertone_warmth = 0.68
    elif any(w in complexion for w in ("brown", "caramel", "bronze")):
        g.skin_melanin = 0.62
    elif any(w in complexion for w in ("deep", "dark", "ebony")):
        g.skin_melanin = 0.86

    # Match eye color in context so garment colors cannot fill this field.
    iris = re.search(r"\b(blue|green|hazel|brown|amber|grey|gray)\s+(?:eyes?|iris(?:es)?)\b", text)
    if iris:
        g.iris_hue = "grey" if iris.group(1) == "gray" else iris.group(1)

    # Pose
    if "t-pose" in text or "t pose" in text:
        g.pose = PosePreset.T_POSE
    elif "contrapposto" in text:
        g.pose = PosePreset.CONTRAPPOSTO
    elif "athletic" in text or "action" in text or "sprint" in text:
        g.pose = PosePreset.ATHLETIC

    return g

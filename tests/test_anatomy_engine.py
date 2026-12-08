"""Tests for layered human anatomy generation."""

from img_sculptor.anatomy.musculature import build_musculature_mesh
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.anatomy.skeleton import build_skeleton_mesh
from img_sculptor.anatomy.skin_envelope import build_skin_and_eyes
from img_sculptor.core.schemas import AnatomyGenome


def test_layered_human_anatomy_and_proportions():
    genome = AnatomyGenome(height_cm=180.0, muscle_mass=0.75)
    lm = compute_landmarks(genome)
    rig = build_rig_metadata(lm)
    assert rig["bone_count"] == 20

    skel = build_skeleton_mesh(lm)
    musc = build_musculature_mesh(lm, genome)
    skin, eyes = build_skin_and_eyes(lm, genome, radial_segments=24)

    assert len(skel.faces) > 500
    assert len(musc.faces) > 500
    assert len(skin.faces) > 1000
    assert len(eyes.faces) > 100
    assert skin.is_watertight

    measured_h = float(skin.bounds[1][1] - skin.bounds[0][1])
    assert abs(measured_h - 1.80) < 0.08

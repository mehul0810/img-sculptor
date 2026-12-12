"""Procedural joint guides coexist with the opt-in CT-derived atlas."""
import numpy as np
import pytest

from img_sculptor.anatomy.hands import hand_coordinates
from img_sculptor.anatomy.atlas_bones import _foot_bones, _hand_bones
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.skeleton import build_skeleton_mesh
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


CARPALS = {"scaphoid", "lunate", "triquetrum", "pisiform",
           "trapezium", "trapezoid", "capitate", "hamate"}
TARSALS = {"talus", "calcaneus", "navicular", "cuboid",
           "medial_cuneiform", "intermediate_cuneiform", "lateral_cuneiform"}


@pytest.mark.parametrize("height", [120., 175., 220.])
@pytest.mark.parametrize("pose", list(PosePreset))
def test_joint_guides_are_closed_and_bind_to_correct_joint(height, pose):
    lm = compute_landmarks(AnatomyGenome(height_cm=height, pose=pose))
    bone = build_skeleton_mesh(lm, atlas=True)
    assert bone.is_volume and np.isfinite(bone.vertices).all()
    bindings = bone.metadata["anatomy_bindings"]
    start = 0
    for stop, owner, label in bindings:
        assert start < stop <= len(bone.vertices)
        if label in CARPALS:
            assert owner in {"wrist_L", "wrist_R"}
        if label in TARSALS:
            assert owner in {"ankle_L", "ankle_R"}
        start = stop
    assert start == len(bone.vertices)
    for label in CARPALS | TARSALS:
        assert sum(item[2] == label for item in bindings) == 2
    assert not any(item[2] in {"carpals", "hindfoot"} for item in bindings)


def test_joint_guides_remain_procedural_closed_and_mirror():
    lm = compute_landmarks(AnatomyGenome())
    feet = []
    for side in ("L", "R"):
        ankle = np.asarray(lm.joints["ankle_"+side])
        wrist = np.asarray(lm.joints["wrist_"+side])
        elbow = np.asarray(lm.joints["elbow_"+side])
        hand = dict(_hand_bones(wrist, elbow, lm.total_height, side))
        foot = dict(_foot_bones(ankle, lm.total_height, side))
        assert set(hand) == CARPALS and set(foot) == TARSALS
        for mesh in list(hand.values()) + list(foot.values()):
            assert mesh.is_volume
        # Their centers stay near the fitted palm, not the finger tips.
        palm, _, length = hand_coordinates(np.array([[0., .12, 0.]]),
                                            wrist, elbow, lm.total_height, side)
        assert max(np.linalg.norm(m.centroid-palm[0]) for m in hand.values()) < .13*length
        feet.append({name: mesh.centroid-ankle for name,mesh in foot.items()})
    for label in TARSALS:
        np.testing.assert_allclose(feet[0][label]*[-1,1,1], feet[1][label], atol=1e-12)


def test_default_skeleton_keeps_legacy_joint_guides():
    lm = compute_landmarks(AnatomyGenome())
    labels = [item[2] for item in build_skeleton_mesh(lm).metadata["anatomy_bindings"]]
    assert labels.count("carpals") == 2 and labels.count("hindfoot") == 2
    assert not (set(labels) & (CARPALS | TARSALS))

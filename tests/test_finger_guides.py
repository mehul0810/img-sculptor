"""Finger guides remain inside the shared hand surface in the rest pose."""
import numpy as np
import pytest

from img_sculptor.anatomy.hands import build_hand, hand_skeleton
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, PosePreset
from img_sculptor.pipeline.path_tracer import _BVH


def _inside(mesh, points):
    """Use repeated ray crossings and an independently built triangle BVH."""
    origin = np.asarray(points, dtype=float).copy()
    direction = np.tile([.9137, .1679, .365], (len(points), 1))
    tree = _BVH(np.asarray(mesh.vertices)[mesh.faces])
    active = np.arange(len(points))
    inside = np.zeros(len(points), dtype=bool)
    for _ in range(30):
        distance, hit, _ = tree.intersect(origin[active], direction[active])
        active = active[hit >= 0]
        if not len(active):
            return inside
        inside[active] = ~inside[active]
        origin[active] += (distance[hit >= 0, None] + 1e-7)*direction[active]
    raise AssertionError('Too many ray crossings')


@pytest.mark.parametrize('pose', list(PosePreset))
@pytest.mark.parametrize('height', [120, 175, 220])
@pytest.mark.parametrize('side', ['L', 'R'])
def test_bone_guide_vertices_and_face_centers_inside_each_hand(pose, height, side):
    lm = compute_landmarks(AnatomyGenome(height_cm=height, pose=pose))
    wrist, elbow = [np.asarray(lm.joints[f'{key}_{side}']) for key in ('wrist', 'elbow')]
    hand, _ = build_hand(wrist, elbow, lm.total_height, side)
    pieces = hand_skeleton(wrist, elbow, lm.total_height, side)
    labels = [label for label, _ in pieces]
    assert labels.count('carpals') == 1
    assert labels.count('metacarpal') == 5
    assert labels.count('finger_phalanx') == 14
    assert all(mesh.is_watertight and mesh.is_volume for _, mesh in pieces)
    for label, bone in pieces:
        points = np.vstack((bone.vertices, bone.triangles_center))
        assert _inside(hand, points).all(), label

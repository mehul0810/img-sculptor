"""Check the region-aware skin weights in the exported, animated GLB."""

import numpy as np
import pytest
import trimesh

from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.glb_skinner import (
    _compute_region_skin_weights,
    _compute_segment_skin_weights,
    _read_accessor,
    _read_glb,
    attach_skin_and_animation_to_glb,
)


def _rig():
    return build_rig_metadata(compute_landmarks(AnatomyGenome()))


def _weight_for(joints, weights, index):
    return (weights * (joints == index)).sum(axis=1)


def test_limbs_use_their_own_chain_and_end_joints():
    rig = _rig()
    bones = rig["bones"]
    ids = {b["name"]: i for i, b in enumerate(bones)}
    pos = {b["name"]: np.asarray(b["position"]) for b in bones}
    # Each hand is explicitly below the hip. The old height classifier would
    # bind these vertices to legs. Extend beyond the wrist along the forearm.
    points = []
    bindings = []
    for side in ("L", "R"):
        elbow, wrist = pos[f"elbow_{side}"], pos[f"wrist_{side}"]
        hand = wrist + .5 * (wrist - elbow)
        hand[1] = min(hand[1], pos[f"hip_{side}"][1] - .03)
        points.append(hand)
        bindings.append([len(points), f"arm_{side}"])
    # A shoulder point should interpolate into its clavicle.
    points.append(pos["shoulder_L"])
    bindings.append([len(points), "arm_L"])
    # Toe beyond the ankle belongs to its ankle, even if its x-coordinate
    # crosses the body centre line.
    knee, ankle = pos["knee_R"], pos["ankle_R"]
    points.append(ankle + .25*(ankle-knee))
    bindings.append([len(points), "leg_R"])
    # Head surface follows the same rigid joint as the eyes.
    points.append(pos["head"] + [0, .02, 0])
    bindings.append([len(points), "head"])
    vertices = np.asarray(points)
    j, w = _compute_region_skin_weights(vertices, bones, bindings)

    assert np.allclose(w.sum(axis=1), 1)
    assert _weight_for(j, w, ids["wrist_L"])[0] > .99
    assert _weight_for(j, w, ids["wrist_R"])[1] > .99
    assert _weight_for(j, w, ids["clavicle_L"])[2] > .25
    assert _weight_for(j, w, ids["shoulder_L"])[2] > .65
    assert _weight_for(j, w, ids["ankle_R"])[3] > .99
    assert _weight_for(j, w, ids["head"])[4] == 1
    for i, forbidden in enumerate(("knee_L", "knee_R")):
        assert _weight_for(j, w, ids[forbidden])[i] == 0

    old_joints, old_weights = _compute_segment_skin_weights(vertices[:2], bones)
    assert _weight_for(old_joints, old_weights, ids["wrist_L"])[0] == 0


@pytest.mark.parametrize("bindings", [
    [],
    [[0, "head"]],
    [[2, "head"]],
    [[1, "unknown"]],
    [[1, ["head"]]],
])
def test_region_bindings_reject_invalid_coverage(bindings):
    with pytest.raises(ValueError):
        _compute_region_skin_weights(np.zeros((1, 3)), _rig()["bones"], bindings)


def test_glb_export_preserves_regions_and_head_eye_binding(tmp_path):
    rig = _rig()
    bones = rig["bones"]
    ids = {bone["name"]: i for i, bone in enumerate(bones)}
    pos = {bone["name"]: np.asarray(bone["position"]) for bone in bones}
    regions = []
    bindings = []
    vertex_count = 0
    for region, point in (
        ("arm_L", pos["wrist_L"] + .2*(pos["wrist_L"]-pos["elbow_L"])),
        ("arm_R", pos["wrist_R"] + .2*(pos["wrist_R"]-pos["elbow_R"])),
        ("head", pos["head"]),
    ):
        part = trimesh.creation.box(extents=(.004, .004, .004))
        part.apply_translation(point)
        regions.append(part)
        vertex_count += len(part.vertices)
        bindings.append([vertex_count, region])
    skin = trimesh.util.concatenate(regions)
    eyes = trimesh.creation.icosphere(subdivisions=1, radius=.006)
    eyes.apply_translation(pos["head"])
    scene = trimesh.Scene()
    scene.add_geometry(skin, node_name="skin", geom_name="skin_envelope")
    scene.add_geometry(eyes, node_name="eyes", geom_name="human_eyes")
    path = tmp_path / "character.glb"
    path.write_bytes(scene.export(file_type="glb", include_normals=True))
    rig["surface_bindings"] = bindings
    attach_skin_and_animation_to_glb(path, rig)

    doc, binary = _read_glb(path)
    nodes = {node.get("name"): node for node in doc["nodes"]}
    primitive = doc["meshes"][nodes["skin"]["mesh"]]["primitives"][0]
    vertices = _read_accessor(doc, binary, primitive["attributes"]["POSITION"])
    assert np.allclose(vertices, skin.vertices, atol=1e-6)
    joints = _read_accessor(doc, binary, primitive["attributes"]["JOINTS_0"])
    weights = _read_accessor(doc, binary, primitive["attributes"]["WEIGHTS_0"])
    assert np.allclose(weights.sum(axis=1), 1)
    n = len(regions[0].vertices)
    assert np.all(_weight_for(joints, weights, ids["wrist_L"])[:n] > .99)
    assert np.all(_weight_for(joints, weights, ids["wrist_R"])[n:2*n] > .99)
    assert np.all(_weight_for(joints, weights, ids["head"])[2*n:] == 1)

    eye = doc["meshes"][nodes["eyes"]["mesh"]]["primitives"][0]
    eye_joints = _read_accessor(doc, binary, eye["attributes"]["JOINTS_0"])
    eye_weights = _read_accessor(doc, binary, eye["attributes"]["WEIGHTS_0"])
    assert np.all(_weight_for(eye_joints, eye_weights, ids["head"]) == 1)

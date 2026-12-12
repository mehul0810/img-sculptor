"""The exported internal layers must remain articulated and anatomically ordered."""
import json

import numpy as np
import pytest
from PIL import Image
import trimesh

from img_sculptor.anatomy.face_surface import _displace_relief
from img_sculptor.anatomy.musculature import build_musculature_mesh
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.anatomy.skeleton import build_skeleton_mesh
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, QualityProfile
from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb, _write_glb, _validate_anatomy
from img_sculptor.pipeline.harness import create_asset, validate_asset
from img_sculptor.pipeline.motion import balanced_stride, check_clip


@pytest.mark.parametrize("pose", list(PosePreset))
@pytest.mark.parametrize("height,limb", [(120, .85), (120, 1.18), (220, .85), (220, 1.18)])
def test_extreme_settings_keep_joint_order_and_arm_lengths(pose, height, limb):
    lm = compute_landmarks(AnatomyGenome(height_cm=height, limb_length_factor=limb, pose=pose))
    assert lm.y_ankle < lm.y_knee < lm.y_hip < lm.joints["pelvis"][1] < lm.y_navel
    assert lm.y_navel < lm.y_chest < lm.y_shoulder < lm.y_neck_base < lm.y_chin < lm.y_eye
    assert 7.6-1e-8 <= lm.total_height/lm.head_height <= 8.
    for side in ("_L", "_R"):
        arm = np.array([lm.joints[name+side] for name in ("shoulder", "elbow", "wrist")])
        np.testing.assert_allclose(np.linalg.norm(np.diff(arm, axis=0), axis=1),
                                   lm.total_height*limb*np.array([.186, .146]))


def test_anatomy_guides_have_separate_bones_and_closed_muscles():
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    bones = build_skeleton_mesh(lm)
    muscle = build_musculature_mesh(lm, genome)
    assert bones.is_volume and muscle.is_volume
    labels = [x[2] for x in bones.metadata["anatomy_bindings"]]
    assert labels.count("vertebra") == 24
    for side in ("L", "R"):
        assert labels.count("rib_"+side) == 12
    for part in ("humerus", "radius", "ulna", "femur", "tibia", "fibula", "patella"):
        assert labels.count(part) == 2
    assert labels.count("finger_phalanx") == 28
    assert labels.count("metacarpal") == 10


def test_balance_reacts_to_moving_mass_and_preserves_total_weight():
    lm = compute_landmarks(AnatomyGenome())
    rig = build_rig_metadata(lm)
    feet = np.array([[x, 0, z] for x in (.119, -.119) for z in (-.07, .16)])
    tracks, report, force = balanced_stride(rig["bones"], feet)
    errors = report["peak_com_error_mm_by_iteration"]
    assert errors[-1] < .02 < errors[0]
    assert sum(report["segment_mass_fractions"].values()) == pytest.approx(1)
    np.testing.assert_allclose(force.mean(axis=0), [0., 9.81*report["mass_prior_kg"], 0.], atol=1e-8)
    assert len(report["joint_reaction_n"]) == 10
    # Move only the left arm mass outwards. Keeping the same feet and the
    # same nominal pendulum target must result in a compensating root shift.
    next(b for b in rig["bones"] if b["name"] == "wrist_L")["position"][0] += .10
    other, _, _ = balanced_stride(rig["bones"], feet)
    assert np.mean(other["root", "translation"][:, 0]-tracks["root", "translation"][:, 0]) < -.001


def test_face_relief_moves_only_interior_vertices_and_preserves_topology():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    before = mesh.vertices.copy()
    uv = np.tile([.5, .4], (len(before), 1))
    uv[0] = (0., .5)
    uv[1] = (416/700, 1-285/576)
    _displace_relief(mesh, 0, len(before), uv, Image.new("L", (32, 32), 255), 1.)
    np.testing.assert_array_equal(mesh.vertices[:2], before[:2])
    np.testing.assert_allclose(np.linalg.norm(mesh.vertices[2:]-before[2:], axis=1), .00023)
    assert mesh.is_volume


def test_revalidate_rejects_unbound_layers_wrong_joints_and_static_contractions(tmp_path):
    pkg = tmp_path/"rig"
    made = create_asset("Fictional hiker", pkg, quality=QualityProfile.DRAFT, simulate=True)
    assert not made.quality_report.failed_gates
    rig = json.loads((pkg/"rig.json").read_text())
    doc, buf = _read_glb(pkg/"model.glb")
    nodes = {n["name"]: n for n in doc["nodes"] if "mesh" in n}
    muscle = doc["meshes"][nodes["muscles"]["mesh"]]
    assert len(muscle["weights"]) == 8
    prim, = muscle["primitives"]
    skin = doc["meshes"][nodes["skin"]["mesh"]]
    _validate_anatomy(doc, buf, rig["anatomy_bindings"])
    for attr in ("JOINTS_0", "WEIGHTS_0"):
        idx = prim["attributes"][attr]
        data = _read_accessor(doc, buf, idx)
        data[0, 0] = 0
        off = doc["bufferViews"][doc["accessors"][idx]["bufferView"]]["byteOffset"]
        damaged = buf.copy()
        damaged[off:off+data.nbytes] = data.tobytes()
        with pytest.raises(ValueError):
            _validate_anatomy(doc, damaged, rig["anatomy_bindings"])
    target = prim["targets"][0]["POSITION"]
    acc = doc["accessors"][target]
    start = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
    damaged = buf.copy()
    damaged[start:start+acc["count"]*12] = bytes(acc["count"]*12)
    with pytest.raises(ValueError, match="Missing muscle contraction"):
        check_clip(doc, damaged, skin, rig)
    for name in ("skeleton", "muscles"):
        del nodes[name]["skin"]
        _write_glb(pkg/"model.glb", doc, buf)
        assert "L2_skinned_glb_and_animation" in validate_asset(pkg).failed_gates
        nodes[name]["skin"] = 0

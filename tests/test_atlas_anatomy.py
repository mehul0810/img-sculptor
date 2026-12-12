"""Atlas data must be optional, mirrored correctly and credited in portable exports."""
import json

import numpy as np
import pytest

from img_sculptor.anatomy.atlas_bones import NOTICE, credits
from img_sculptor.anatomy.muscle_paths import paths
from img_sculptor.anatomy.musculature import build_musculature_mesh
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.skeleton import build_skeleton_mesh
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, QualityProfile
from img_sculptor.pipeline.glb_skinner import _read_glb
from img_sculptor.pipeline.harness import create_asset, validate_asset


@pytest.mark.parametrize("pose", list(PosePreset))
def test_atlas_substitutes_closed_bilateral_guides(pose):
    genome = AnatomyGenome(pose=pose)
    lm = compute_landmarks(genome)
    skeleton = build_skeleton_mesh(lm, atlas=True)
    muscle = build_musculature_mesh(lm, genome, atlas=True)
    assert skeleton.is_volume and muscle.is_volume
    assert len(skeleton.vertices) > len(build_skeleton_mesh(lm).vertices)
    for mesh in (skeleton, muscle):
        bindings = mesh.metadata["anatomy_bindings"]
        ends = [0] + [end for end, _, _ in bindings]
        assert ends[-1] == len(mesh.vertices) and np.all(np.diff(ends) > 0)
        assert all(joint in lm.joints for _, joint, _ in bindings)
    labels = [label for _, _, label in skeleton.metadata["anatomy_bindings"]]
    assert labels.count("cranium") == labels.count("mandible") == 1
    assert labels.count("vertebra") == 24 and labels.count("tibia") == 2
    labels = [label for _, _, label in muscle.metadata["anatomy_bindings"]]
    assert labels.count("semitendinosus") == labels.count("vastus_medialis") == 2
    assert labels.count("gastrocnemius") == 4
    left, right = paths(lm, "L"), paths(lm, "R")
    assert len(left) == 11
    for key, points in left.items():
        assert np.all(points[:, 0] > 0) and np.all(right[key][:, 0] < 0)
        # The contrapposto pose shifts both hips to one side of the pelvis.
        if pose != PosePreset.CONTRAPPOSTO:
            np.testing.assert_allclose(points*[-1, 1, 1], right[key], atol=1e-9)
    if pose == PosePreset.CONTRAPPOSTO:
        assert left["recfem"][0, 0]+right["recfem"][0, 0] > .04
        np.testing.assert_allclose(left["soleus"]*[-1, 1, 1], right["soleus"], atol=1e-9)
    with pytest.raises(ValueError):
        paths(lm, "unknown")


def test_atlas_credits_survive_standalone_export(tmp_path):
    folder = tmp_path/"atlas"
    result = create_asset("Fictional hiker", folder, quality=QualityProfile.DRAFT,
                          atlas_anatomy=True, simulate=True)
    assert result.atlas_anatomy
    assert not validate_asset(folder).failed_gates
    assert result.provenance["atlas_anatomy"]["notice"] == NOTICE
    rig = json.loads((folder/"rig.json").read_text())
    assert rig["atlas_anatomy"] and rig["body_fat"] == result.genome.body_fat
    assert (folder/NOTICE).read_text() == credits()
    glb, _ = _read_glb(folder/"model.glb")
    for text in (glb["asset"]["copyright"], (folder/"skeleton.obj").read_text(),
                 (folder/"muscles.obj").read_text()):
        assert "BoneHub" in text and "creativecommons.org/licenses/by/4.0" in text
        assert "Copyright (c) 2015 Stanford University" in text


def test_invalid_atlas_flag_does_not_create_package(tmp_path):
    folder = tmp_path/"invalid"
    with pytest.raises(ValueError):
        create_asset("Fictional hiker", folder, atlas_anatomy="no")
    assert not folder.exists()

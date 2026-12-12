"""The jacket yoke and collar keep a bounded shape across body sizes."""
import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import parse_clothing_spec
from img_sculptor.anatomy.outerwear import build_torso
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, PosePreset


@pytest.mark.parametrize("pose", list(PosePreset))
@pytest.mark.parametrize("height,length,segments", [(120, .85, 20), (175, 1., 36), (220, 1.18, 48)])
def test_shoulder_and_collar_follow_smooth_bounded_profiles(pose, height, length, segments):
    genome = AnatomyGenome(height_cm=height, limb_length_factor=length, pose=pose)
    lm = compute_landmarks(genome)
    _, shell, uv = build_torso(lm, genome, parse_clothing_spec("hiker"), segments)[0]
    _, start, rows, cols = shell.metadata["panels"][0]
    grid = shell.vertices[start:start+rows*cols].reshape(rows,cols,3)
    # Front and rear columns are never part of the armhole.
    for column in (0, cols//2):
        assert (np.diff(grid[:,column,1]) > 0).all()
    y = grid[:,cols//2,1]
    index = np.argmin(abs(y-lm.y_shoulder))
    for column in (cols//4, 3*cols//4):
        drop = y[index]-grid[index,column,1]
        assert .003*lm.total_height < drop < .009*lm.total_height
    # The top edge follows a lower front, while preserving the rear height.
    difference = grid[-1,0,1]-grid[-1,cols//2,1]
    assert difference == pytest.approx(.004*lm.total_height,abs=1e-9)
    assert shell.is_volume and shell.is_winding_consistent
    assert len(uv) == len(shell.vertices) and np.isfinite(uv).all()

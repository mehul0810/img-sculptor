"""Visible evidence and styling controls for the fitted outdoor shell."""
import numpy as np
from PIL import Image
import pytest

from img_sculptor.anatomy.clothed_fitter import parse_clothing_spec
from img_sculptor.anatomy.outerwear import build_torso
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.image_analyzer import analyze_reference_image


@pytest.mark.parametrize("case", ["aligned", "uniform", "offset", "multiple"])
def test_hem_inference_requires_one_matching_transition_on_both_panels(tmp_path, case):
    # The visible body spans rows 10 through 409. Its jacket ends at 47%.
    pixels = np.full((420, 220, 3), 255, dtype=np.uint8)
    coat, pants = (156, 70, 57), (53, 55, 62)
    pixels[10:410, 40:180] = pants
    pixels[10:198, 40:180] = coat
    if case == "uniform":
        pixels[198:410, 40:180] = coat
    if case == "offset":
        pixels[198:210, 110:180] = coat
    if case == "multiple":
        pixels[170:181, 40:180] = pants
    path = tmp_path/"input.png"
    Image.fromarray(pixels).save(path)
    analysis, _ = analyze_reference_image(path, AnatomyGenome())
    name = "jacket_hem_from_top"
    assert name not in analysis.observed
    if case == "aligned":
        assert analysis.inferred[name] == .47
    else:
        assert name not in analysis.inferred


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_garment_hem_and_chest_pocket_follow_explicit_side(side, sign):
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    clothing = parse_clothing_spec(f"jacket with a {side} chest pocket", hem=.473)
    parts = build_torso(lm, genome, clothing, 36)
    assert parts[0][1].bounds[0, 1] == pytest.approx(.527*lm.total_height, abs=.007)
    # The central zipper is common to both jackets. Only the requested one
    # should carry an off-center vertical chain above the hand pockets.
    def chest_zips(parts):
        return [mesh for region, mesh, _ in parts if region == "zip"
                and mesh.bounds[0, 1] > .69*lm.total_height
                and abs(mesh.centroid[0]) > .02]
    zips = chest_zips(parts)
    assert len(zips) == 1 and sign*zips[0].centroid[0] > .03
    assert zips[0].is_volume and zips[0].extents[1] > .10
    assert not chest_zips(build_torso(lm, genome, parse_clothing_spec("jacket"), 36))


@pytest.mark.parametrize("value", [0, .3, .62, True, "0.47", [], float("nan")])
def test_bad_replay_hem_cannot_move_waistband(value):
    assert parse_clothing_spec("jacket", hem=value).jacket_hem_from_top is None

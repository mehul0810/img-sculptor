"""Check the interior of garment openings across supported body sizes."""
import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import parse_clothing_spec
from img_sculptor.anatomy.limbs import build_limbs
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, PosePreset
from img_sculptor.pipeline.path_tracer import _BVH


def _inside(mesh, points):
    origins = np.asarray(points, dtype=float).copy()
    directions = np.tile([.9137, .1679, .365], (len(origins), 1))
    tree = _BVH(np.asarray(mesh.vertices)[mesh.faces])
    active = np.arange(len(origins))
    result = np.zeros(len(origins), dtype=bool)
    for _ in range(20):
        distance, hit, _ = tree.intersect(origins[active], directions[active])
        active = active[hit >= 0]
        if not len(active):
            return result
        result[active] = ~result[active]
        origins[active] += (distance[hit >= 0, None] + 1e-5)*directions[active]
    raise AssertionError("Too many ray crossings")


@pytest.mark.parametrize("pose", list(PosePreset))
@pytest.mark.parametrize("height", [120, 175, 220])
def test_cuff_and_boot_openings_preserve_inner_overlap(pose, height):
    genome = AnatomyGenome(height_cm=height, pose=pose)
    parts = build_limbs(compute_landmarks(genome), genome, parse_clothing_spec("hiker"), 36)
    pants = parts[0][1]
    for side in ("L", "R"):
        sleeve = next(m for region, m, _ in parts if region == "jacket"
                      and m.metadata["binding"] == "arm_"+side)
        cuff = next(m for region, m, _ in parts if region == "cuff"
                    and m.metadata["binding"] == "arm_"+side)
        _, start, rows, cols = sleeve.metadata["panels"][0]
        ring = sleeve.vertices[start+(rows-1)*cols:start+rows*cols]
        center = ring.mean(axis=0, keepdims=True)
        assert _inside(cuff, center+.5*(ring-center)).all()

        _, start, _, cols = next(row for row in pants.metadata["panels"] if row[0] == "leg_"+side)
        # The ring precedes a single cap vertex and the first stored panel row.
        hem = pants.vertices[start-cols-1:start-1]
        center = hem.mean(axis=0, keepdims=True)
        boot = next(m for region, m, _ in parts if region == "boot"
                    and m.metadata["binding"] == "leg_"+side)
        assert _inside(boot, center+.5*(hem-center)).all()

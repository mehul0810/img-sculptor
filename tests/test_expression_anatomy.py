"""Expression controls should move related features without separating lash roots."""

import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import build_clothed_human_mesh, parse_clothing_spec
from img_sculptor.anatomy.head import _template, lash_paths
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.glb_skinner import _build_facs_morph_deltas


def _pose(segments):
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    mesh, _ = build_clothed_human_mesh(lm, genome, parse_clothing_spec("hiker"), segments)
    rig = build_rig_metadata(lm)
    key, topology = ("smooth", "hm08_smooth") if segments >= 32 else ("base", "hm08_base")
    rig.update(surface_bindings=mesh.metadata["surface_bindings"], head_topology=topology)
    start = 0
    for end, region in rig["surface_bindings"]:
        if region == "head":
            break
        start = end
    count = len(_template()[key])
    return mesh, _template()[key][:, :3], start, count, _build_facs_morph_deltas(mesh.vertices, rig)


@pytest.mark.parametrize("segments", [20, 36])
def test_smile_lifts_corners_cheeks_and_lower_lids_without_moving_body(segments):
    mesh, template, start, count, deltas = _pose(segments)
    assert list(deltas) == ["blink", "jaw_open", "smile", "brow_furrow"]
    smile = deltas["smile"]
    assert np.isfinite(smile).all()
    assert np.count_nonzero(smile[:start]) == 0
    assert np.linalg.norm(smile, axis=1).max() < .02
    x, y, z = template.T
    a = abs(x)
    front = z > 1.2
    corner = front & (a > .14) & (a < .24) & (y > 6.58) & (y < 6.70)
    cheek = front & (a > .25) & (a < .50) & (y > 6.80) & (y < 7.08)
    lid = front & (a > .22) & (a < .42) & (y > 7.22) & (y < 7.26)
    brow = front & (a > .32) & (a < .48) & (y > 7.42) & (y < 7.50)
    for group, min_y in ((corner,.0015),(cheek,.0003),(lid,.0003),(brow,.00003)):
        assert group.sum() > 5
        assert smile[start:start+count][group, 1].mean() > min_y
    corners = smile[start:start+count][corner]
    assert np.mean(corners[:, 0]*x[corner]) > 0


def test_smile_and_blink_keep_upper_and_lower_lash_roots_close():
    mesh, _, start, count, delta = _pose(36)
    paths = lash_paths()
    amount = int(np.prod(paths.shape[:2]))*4
    section = slice(start+count, start+count+amount)
    shape = (*paths.shape[:2], 4, 3)
    initial = mesh.vertices[section].reshape(shape).mean(axis=2)
    smile = delta["smile"][section].reshape(shape).mean(axis=2)
    blink = delta["blink"][section].reshape(shape).mean(axis=2)
    for weight in (0., .5, 1.):
        posed = initial + blink + weight*smile
        for side in (-1, 1):
            selection = side*paths[:, 0, 0] > 0
            upper = posed[selection & (paths[:, 0, 1] > 7.285)]
            lower = posed[selection & (paths[:, 0, 1] < 7.285)]
            gap = np.interp(abs(lower[:,0,0]), abs(upper[:,0,0]), upper[:,0,1])-lower[:,0,1]
            assert np.max(np.abs(gap)) < .0015
            assert np.all(upper[:, -1, 1] < upper[:, 0, 1])


def test_smooth_head_smile_survives_skinned_glb_export(tmp_path):
    import trimesh
    from img_sculptor.anatomy.atlas import SURFACE_LAYOUT, generate_clothed_textures
    from img_sculptor.pipeline.exporter import export_asset_package
    from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb
    from img_sculptor.pipeline.harness import _apply_materials

    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    clothing = parse_clothing_spec("hiker")
    skin, eyes = build_clothed_human_mesh(lm, genome, clothing, 36)
    rig = build_rig_metadata(lm)
    rig.update(surface_bindings=skin.metadata["surface_bindings"],
               surface_layout=SURFACE_LAYOUT, head_topology="hm08_smooth")
    expected = _build_facs_morph_deltas(skin.vertices, rig)["smile"]
    muscles, skeleton = trimesh.creation.box(), trimesh.creation.box()
    textures = generate_clothed_textures(genome, clothing, 256)
    _apply_materials(skin, eyes, muscles, skeleton, genome, 256, textures)
    export_asset_package(tmp_path, skin, eyes, muscles, skeleton, textures, rig)
    doc, binary = _read_glb(tmp_path / "model.glb")
    node = next(node for node in doc["nodes"] if node.get("name") == "skin")
    head = doc["meshes"][node["mesh"]]
    assert head["extras"]["targetNames"] == ["blink", "jaw_open", "smile", "brow_furrow"]
    access = head["primitives"][0]["targets"][2]["POSITION"]
    np.testing.assert_allclose(_read_accessor(doc, binary, access), expected, atol=1e-7)

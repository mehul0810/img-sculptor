import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import build_clothed_human_mesh, parse_clothing_spec
from img_sculptor.anatomy.head import _template, lash_paths, oral_surface
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.glb_skinner import _build_facs_morph_deltas


@pytest.mark.parametrize('segments,topology,key', [(20, 'hm08_base', 'base'), (36, 'hm08_smooth', 'smooth')])
def test_expressions_only_affect_face_lashes_and_mouth(segments, topology, key):
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    mesh, _ = build_clothed_human_mesh(lm, genome, parse_clothing_spec('hiker'), segments)
    rig = build_rig_metadata(lm)
    rig.update(surface_bindings=mesh.metadata['surface_bindings'], head_topology=topology)
    start = 0
    for end, region in rig['surface_bindings']:
        if region == 'head':
            break
        start = end
    count = len(_template()[key])
    lashes = int(np.prod(lash_paths().shape[:2]))*4 if key == 'smooth' else 0
    targets = _build_facs_morph_deltas(mesh.vertices, rig)
    assert set(targets) == {'blink', 'jaw_open', 'smile', 'brow_furrow'}
    mouth = start + count + lashes
    end = mouth + len(oral_surface().vertices)
    for name, delta in targets.items():
        assert delta.shape == mesh.vertices.shape
        assert np.isfinite(delta).all()
        assert np.count_nonzero(delta[:start]) == 0
        if name in ("smile", "jaw_open"):
            assert np.max(np.linalg.norm(delta[mouth:end], axis=1)) > .0005
        else:
            assert np.count_nonzero(delta[mouth:end]) == 0
        assert np.count_nonzero(delta[end:]) == 0
        assert np.linalg.norm(delta, axis=1).max() < .02
    assert np.linalg.norm(targets['blink'], axis=1).max() > .004
    assert np.linalg.norm(targets['smile'], axis=1).max() > .001
    if lashes:
        motion = targets['blink'][start+count:start+count+lashes]
        assert np.min(motion[:, 1]) < -.004
        assert np.max(motion[:, 1]) > .001
        paths = lash_paths()
        rings = mesh.vertices[start+count:start+count+lashes]
        for weight in (0., .5, 1.):
            centers = (rings+weight*motion).reshape(*paths.shape[:2], 4, 3).mean(axis=2)
            for sign in (-1, 1):
                on_side = sign*paths[:, 0, 0] > 0
                upper = centers[on_side & (paths[:, 0, 1] > 7.285)]
                lower = centers[on_side & (paths[:, 0, 1] < 7.285)]
                assert len(upper) == 70 and len(lower) == 35
                gap = np.interp(abs(lower[:, 0, 0]), abs(upper[:, 0, 0]), upper[:, 0, 1]) - lower[:, 0, 1]
                if weight < 1:
                    assert np.min(gap) > 0
                else:
                    # The rows meet within one millimeter and the upper
                    # lashes point down instead of stretching up the lid.
                    assert np.max(abs(gap)) < .001
                    assert np.all(upper[:, -1, 1] < upper[:, 0, 1])


def test_unknown_or_missing_head_binding_is_rejected():
    vertices = np.zeros((4, 3))
    with pytest.raises(ValueError, match='Unsupported head topology'):
        _build_facs_morph_deltas(vertices, {'head_topology': 'unknown'})
    with pytest.raises(ValueError, match='expected topology'):
        _build_facs_morph_deltas(vertices, {'head_topology': 'hm08_smooth', 'surface_bindings': [[4, 'torso']]})


def test_export_contains_topology_specific_expression_targets(tmp_path):
    import trimesh
    from img_sculptor.anatomy.atlas import SURFACE_LAYOUT, generate_clothed_textures
    from img_sculptor.pipeline.exporter import export_asset_package
    from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb
    from img_sculptor.pipeline.harness import _apply_materials

    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    clothing = parse_clothing_spec('hiker')
    skin, eyes = build_clothed_human_mesh(lm, genome, clothing, 20)
    rig = build_rig_metadata(lm)
    rig.update(surface_bindings=skin.metadata['surface_bindings'],
               surface_layout=SURFACE_LAYOUT, head_topology='hm08_base')
    targets = _build_facs_morph_deltas(skin.vertices, rig)
    muscles, skeleton = trimesh.creation.box(), trimesh.creation.box()
    textures = generate_clothed_textures(genome, clothing, 256)
    _apply_materials(skin, eyes, muscles, skeleton, genome, 256, textures)
    export_asset_package(tmp_path, skin, eyes, muscles, skeleton, textures, rig)
    doc, binary = _read_glb(tmp_path/'model.glb')
    node = next(node for node in doc['nodes'] if node.get('name') == 'skin')
    exported = doc['meshes'][node['mesh']]
    for index, name in enumerate(exported['extras']['targetNames']):
        access = exported['primitives'][0]['targets'][index]['POSITION']
        np.testing.assert_allclose(_read_accessor(doc, binary, access), targets[name], atol=1e-7)

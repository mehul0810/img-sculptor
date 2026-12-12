import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import build_clothed_human_mesh, parse_clothing_spec
from img_sculptor.anatomy.head import _template
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.glb_skinner import _build_facs_morph_deltas


@pytest.mark.parametrize('segments,topology,key', [(20, 'hm08_base', 'base'), (36, 'hm08_smooth', 'smooth')])
def test_expressions_only_affect_face_and_upper_lashes(segments, topology, key):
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
    lashes = 56*5*4 if key == 'smooth' else 0
    targets = _build_facs_morph_deltas(mesh.vertices, rig)
    assert set(targets) == {'blink', 'jaw_open', 'smile', 'brow_furrow'}
    for delta in targets.values():
        assert delta.shape == mesh.vertices.shape
        assert np.isfinite(delta).all()
        assert np.count_nonzero(delta[:start]) == 0
        assert np.count_nonzero(delta[start+count+lashes:]) == 0
        assert np.linalg.norm(delta, axis=1).max() < .02
    assert np.linalg.norm(targets['blink'], axis=1).max() > .004
    assert np.linalg.norm(targets['smile'], axis=1).max() > .001
    if lashes:
        assert np.linalg.norm(targets['blink'][start+count:start+count+lashes], axis=1).max() > .004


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

"""The extra hairline fibers must remain attached and preserve tail topology."""

import numpy as np

from img_sculptor.anatomy.head import _groom


def test_inserted_hairline_fibers_follow_existing_neighbor_paths():
    steps = 96
    _, core, _, fibers = _groom(steps, lambda p: p, 1.)
    mesh = fibers[1]
    first, end = mesh.metadata['tail_vertex_range']
    scalp_count = 12*steps
    hairline_count = 2*steps + steps//2
    inserted_count = 144
    assert first == (scalp_count+hairline_count+inserted_count)*12*4
    paths = np.asarray(mesh.vertices[:first]).reshape(-1, 12, 4, 3).mean(axis=2)
    baby = paths[scalp_count:scalp_count+hairline_count]
    inserted = paths[scalp_count+hairline_count:]
    neighbors = np.rint(np.linspace(0, hairline_count-2, inserted_count)).astype(int)
    assert len(np.unique(neighbors)) == inserted_count
    np.testing.assert_allclose(inserted, .5*(baby[neighbors]+baby[neighbors+1]), atol=1e-10)
    assert end <= 19*steps*48
    assert (end-first)//96 == 144
    assert mesh.metadata['tail_guide'] == core[1].metadata['tail_guide']

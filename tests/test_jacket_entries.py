"""Jacket entry and folded-edge topology across supported body sizes."""
import numpy as np
import pytest

from img_sculptor.anatomy.clothed_fitter import parse_clothing_spec
from img_sculptor.anatomy.outerwear import build_torso
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome


@pytest.mark.parametrize("segments,height", [(20, 120), (36, 170), (48, 220)])
def test_jacket_edges_are_closed_and_have_two_recesses(segments, height):
    genome = AnatomyGenome(height_cm=height)
    lm = compute_landmarks(genome)
    _, shell, uv = build_torso(lm, genome, parse_clothing_spec("hiker"), segments)[0]
    _, start, rows, cols = shell.metadata["panels"][0]
    begin, end = shell.metadata["shell_rim"]
    assert start == 0 and begin == rows*cols+2 and end == len(shell.vertices)
    assert shell.is_watertight and shell.is_volume and shell.is_winding_consistent
    assert shell.area_faces.min() > 1e-12 and len(uv) == len(shell.vertices)
    assert np.isfinite(shell.vertices).all() and np.isfinite(uv).all()
    y = np.mean(shell.vertices[:rows*cols, 1].reshape(rows, cols), axis=1)
    low = np.searchsorted(y, lm.y_shoulder-.058*lm.total_height)
    high = np.searchsorted(y, lm.y_shoulder-.006*lm.total_height)
    row = (low+high)//2
    face_indices = set(shell.faces.ravel())
    # Central grid vertices move inward, forming the end of each recess.
    # Adjacent indexed boundary vertices connect to the recessed lining.
    for middle in (cols//4, 3*cols//4):
        assert row*cols+middle in face_indices
        boundary = low*cols+middle
        assert boundary in face_indices
        adjacent = shell.faces[np.any(shell.faces == boundary, axis=1)]
        assert np.any(adjacent >= begin)
        interior_x = abs(shell.vertices[row*cols+middle, 0])
        edge_x = (abs(shell.vertices[low*cols+middle, 0])+
                  abs(shell.vertices[high*cols+middle, 0]))/2
        assert edge_x-interior_x > .02*lm.total_height/1.7
    # The two cap centers and a physical inset rim survive the operation.
    for row, center in ((0, rows*cols), (rows-1, rows*cols+1)):
        edges = shell.faces[np.any(shell.faces == center, axis=1)]
        assert len(edges) == cols and np.all(edges[edges != center] >= begin)
        outside = shell.vertices[row*cols:(row+1)*cols]
        cap = np.unique(edges[edges != center])
        assert np.linalg.norm(shell.vertices[cap]-outside, axis=1).min() > .001


@pytest.mark.parametrize("height,length,segments", [(120, .85, 20), (220, 1.18, 48)])
def test_assembled_jacket_connects_both_sleeves_without_unused_vertices(height, length, segments):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from img_sculptor.anatomy.clothed_fitter import build_clothed_human_mesh

    genome = AnatomyGenome(height_cm=height, limb_length_factor=length)
    body, _ = build_clothed_human_mesh(compute_landmarks(genome), genome,
                                      parse_clothing_spec("hiker"), segments)
    faces = np.asarray(body.faces)
    assert body.is_watertight and body.is_volume and body.is_winding_consistent
    assert len(np.unique(faces)) == len(body.vertices)
    pairs = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    graph = coo_matrix((np.ones(len(pairs)*2, dtype=np.uint8),
                        (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                       shape=(len(body.vertices), len(body.vertices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    sleeves = [row for row in body.metadata['panels'] if row[0].startswith('sleeve_')]
    assert len(sleeves) == 2
    for _, first, rows, cols in sleeves:
        assert labels[0] == labels[first] == labels[first+(rows-1)*cols]
        # Bridge triangles must stay local on both axes of the jacket chart.
        shell = faces < body.metadata["shell_end"]
        sleeve = (faces >= first) & (faces < first+rows*cols+2)
        bridges = faces[shell.any(axis=1) & sleeve.any(axis=1)]
        assert len(bridges) >= cols
        assert np.max(np.ptp(body.visual.uv[bridges], axis=1)) < .16

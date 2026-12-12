"""Check fold contact that particle-to-particle repulsion cannot detect."""
import numpy as np
import pytest

from img_sculptor.anatomy.cloth_contact import grid_triangles, separate_triangles, sweep_vertex_triangles


def test_vertex_near_middle_of_remote_face_is_projected_out():
    rows = cols = 8
    x, y = np.meshgrid(np.arange(cols)*.1, np.arange(rows)*.1)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(rows*cols)))
    faces = grid_triangles(rows, cols)
    vertex = 6*cols+5
    triangle = points[faces[cols+1]]
    points[vertex] = triangle.mean(axis=0)+[0, 0, .001]
    free = np.zeros(len(points))
    free[vertex] = 1
    nearest = np.linalg.norm(points-points[vertex], axis=1)
    assert nearest[nearest > 0].min() > .01
    before = points.copy()
    assert separate_triangles(points, free, cols, .01) >= 1
    assert .01 <= points[vertex, 2] < .03
    np.testing.assert_array_equal(points[np.arange(len(points)) != vertex],
                                  before[np.arange(len(points)) != vertex])


def test_periodic_grid_does_not_repel_its_own_adjacent_faces():
    angle = np.arange(16)*2*np.pi/16
    y = np.arange(10)[:, None]*.02
    cylinder = np.stack(np.broadcast_arrays(.07*np.sin(angle), y, .07*np.cos(angle)), axis=-1)
    points = cylinder.reshape(-1, 3).copy()
    assert separate_triangles(points, np.ones(len(points)), 16, .002) == 0
    np.testing.assert_array_equal(points, cylinder.reshape(-1, 3))


def test_invalid_grid_is_rejected():
    with pytest.raises(ValueError):
        separate_triangles(np.zeros((10, 3)), np.ones(10), 4, .01)


@pytest.mark.parametrize('move_face', [False, True])
def test_sweep_catches_crossing_even_when_endpoints_are_clear(move_face):
    rows = cols = 8
    x, y = np.meshgrid(np.arange(cols)*.1, np.arange(rows)*.1)
    old = np.column_stack((x.ravel(), y.ravel(), np.zeros(rows*cols)))
    faces = grid_triangles(rows, cols)
    vertex = 6*cols+5
    tri = faces[cols+1]
    old[vertex] = old[tri].mean(axis=0)+[0, 0, .03 if not move_face else .01]
    points = old.copy()
    if move_face:
        points[tri, 2] += .02
    else:
        points[vertex, 2] = -.03
    free = np.zeros(len(points))
    free[vertex] = 1
    assert sweep_vertex_triangles(old, points, free, cols, .002) >= 1
    assert points[vertex, 2] >= (.022 if move_face else .002)-1e-8

"""Discrete and swept vertex-to-triangle contact for a coarse periodic cloth mesh.

This projection prevents local near-contact in the solver grid. The swept pass
can miss repeated crossings. Neither pass covers edge-to-edge collision or contact
against separate garments. All coordinates and clearances are in metres.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point, points_to_barycentric


def grid_triangles(rows, cols):
    """Connect adjacent courses, closing the circumference without a seam."""
    index = np.arange(rows*cols).reshape(rows, cols)
    a = index[:-1].ravel()
    b = np.roll(index[:-1], -1, axis=1).ravel()
    c = np.roll(index[1:], -1, axis=1).ravel()
    d = index[1:].ravel()
    return np.concatenate((np.stack((a, b, c), axis=1),
                           np.stack((a, c, d), axis=1)))


def separate_triangles(points, free, cols, clearance):
    """Project nonadjacent vertex/face pairs that are closer than clearance.

    The closest point and barycentric coordinates distribute corrections over
    the vertex and its opposing triangle. Pinned points keep zero inverse mass.
    Candidate pairs come from triangle bounding spheres. A grid-neighborhood
    exclusion prevents repulsion between adjacent faces across the seam.
    """
    points = np.asarray(points)
    free = np.asarray(free)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) % cols
            or cols < 3 or len(points) < 3*cols or free.shape != (len(points),)
            or not np.isfinite(points).all() or not np.isfinite(free).all()
            or np.any(free < 0) or not np.isfinite(clearance) or clearance < 0):
        raise ValueError("Invalid cloth grid, inverse masses, or clearance.")
    if clearance == 0:
        return 0
    faces = grid_triangles(len(points)//cols, cols)
    triangles = points[faces]
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles-centers[:, None], axis=2).max(axis=1)
    candidates = cKDTree(centers).query_ball_point(points, radii.max()+clearance)
    counts = np.fromiter(map(len, candidates), int, count=len(points))
    if not counts.sum():
        return 0
    vertex = np.repeat(np.arange(len(points)), counts)
    face = np.concatenate(candidates).astype(int)
    # Adjacent cells share material and must not repel each other.
    dr = np.abs(vertex[:, None]//cols-faces[face]//cols)
    dc = np.abs(vertex[:, None]%cols-faces[face]%cols)
    dc = np.minimum(dc, cols-dc)
    distant = np.all((dr > 1) | (dc > 1), axis=1)
    distance_center = np.linalg.norm(points[vertex]-centers[face], axis=1)
    keep = distant & (distance_center <= radii[face]+clearance)
    vertex, face = vertex[keep], face[keep]
    if not len(vertex):
        return 0
    tri = triangles[face]
    closest = closest_point(tri, points[vertex])
    difference = points[vertex]-closest
    dist = np.linalg.norm(difference, axis=1)
    # A coincident point has no contact normal. A triangle normal is used
    # unless the triangle is degenerate, in which case the pair is ignored.
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    keep = (dist < clearance) & (size > 1e-12)
    vertex, face, tri = vertex[keep], face[keep], tri[keep]
    difference, dist, normal, size = difference[keep], dist[keep], normal[keep], size[keep]
    closest = closest[keep]
    if not len(vertex):
        return 0
    bary = points_to_barycentric(tri, closest)
    bary = np.clip(bary, 0, 1)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-12)
    tri_mass = free[faces[face]]
    inverse_mass = free[vertex]+np.sum(tri_mass*bary*bary, axis=1)
    active = inverse_mass > 0
    vertex, face = vertex[active], face[active]
    difference, dist, normal, size = difference[active], dist[active], normal[active], size[active]
    bary, tri_mass, inverse_mass = bary[active], tri_mass[active], inverse_mass[active]
    if not len(vertex):
        return 0
    direction = np.where((dist > 1e-10)[:, None],
                         difference/np.maximum(dist[:, None], 1e-10), normal/size[:, None])
    correction = direction*((clearance-dist)/inverse_mass)[:, None]
    delta = np.zeros_like(points)
    degree = np.zeros(len(points))
    np.add.at(delta, vertex, correction*free[vertex, None])
    np.add.at(degree, vertex, free[vertex])
    for k in range(3):
        ids = faces[face, k]
        np.add.at(delta, ids, -correction*bary[:, k, None]*tri_mass[:, k, None])
        np.add.at(degree, ids, tri_mass[:, k])
    points += delta/np.maximum(degree[:, None], 1)
    return len(vertex)


def sweep_vertex_triangles(previous, points, free, cols, clearance):
    """Prevent a free grid vertex crossing a nonadjacent moving triangle.

    Candidate particle and triangle paths are linear during the solver step.
    A conservative bounding-sphere search precedes a plane-side crossing test
    and bisection of the moving triangle. The result projects the endpoint to
    its original side of the final triangle plane. Only vertex/face crossings
    with a sign change are covered. Coplanar, edge/edge and repeated crossings
    need other constraints or smaller steps.
    """
    previous = np.asarray(previous, dtype=float)
    points = np.asarray(points)
    free = np.asarray(free)
    if (points.ndim != 2 or points.shape[1] != 3 or previous.shape != points.shape
            or len(points) % cols or cols < 3 or len(points) < 3*cols
            or free.shape != (len(points),) or np.any(free < 0)
            or not all(np.isfinite(x).all() for x in (points, previous, free))
            or not np.isfinite(clearance) or clearance < 0):
        raise ValueError("Invalid swept cloth grid, inverse masses, or clearance.")
    faces = grid_triangles(len(points)//cols, cols)
    before, after = previous[faces], points[faces]
    middle = (before+after)*.5
    centers = middle.mean(axis=1)
    radii = np.linalg.norm(middle-centers[:, None], axis=2).max(axis=1)
    travel = np.linalg.norm(points-previous, axis=1)
    tri_travel = travel[faces].max(axis=1)
    mid_points = (previous+points)*.5
    candidates = cKDTree(centers).query_ball_point(mid_points, radii.max()+travel.max()+clearance)
    counts = np.fromiter(map(len, candidates), int, count=len(points))
    if not counts.sum():
        return 0
    vertex = np.repeat(np.arange(len(points)), counts)
    face = np.concatenate(candidates).astype(int)
    dr = np.abs(vertex[:, None]//cols-faces[face]//cols)
    dc = np.abs(vertex[:, None]%cols-faces[face]%cols)
    dc = np.minimum(dc, cols-dc)
    distant = np.all((dr > 1) | (dc > 1), axis=1)
    separation = np.linalg.norm(mid_points[vertex]-centers[face], axis=1)
    keep = distant & (free[vertex] > 0) & (separation <= radii[face]+.5*(travel[vertex]+tri_travel[face])+clearance)
    vertex, face = vertex[keep], face[keep]
    if not len(vertex):
        return 0
    start_tri, end_tri = before[face], after[face]
    start_point, end_point = previous[vertex], points[vertex]
    def plane(tri, point):
        normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        length = np.linalg.norm(normal,axis=1)
        return np.sum((point-tri[:,0])*normal,axis=1), normal, length
    d0, n0, l0 = plane(start_tri,start_point)
    d1, n1, l1 = plane(end_tri,end_point)
    crossing = (d0*d1 < 0) & (l0 > 1e-12) & (l1 > 1e-12)
    vertex, face = vertex[crossing], face[crossing]
    start_tri, end_tri = start_tri[crossing], end_tri[crossing]
    start_point, end_point = start_point[crossing], end_point[crossing]
    d0, n1, l1 = d0[crossing], n1[crossing], l1[crossing]
    if not len(vertex):
        return 0
    lo = np.zeros(len(vertex)); hi = np.ones(len(vertex))
    for _ in range(12):
        t = .5*(lo+hi)
        tri = start_tri+(end_tri-start_tri)*t[:,None,None]
        pt = start_point+(end_point-start_point)*t[:,None]
        d, _, _ = plane(tri, pt)
        initial_side = d*d0 > 0
        lo = np.where(initial_side,t,lo)
        hi = np.where(initial_side,hi,t)
    t = .5*(lo+hi)
    tri = start_tri+(end_tri-start_tri)*t[:,None,None]
    pt = start_point+(end_point-start_point)*t[:,None]
    bary = points_to_barycentric(tri,pt)
    valid = np.isfinite(bary).all(axis=1) & (bary.min(axis=1) >= -1e-5) & (bary.max(axis=1) <= 1+1e-5)
    vertex, end_tri, end_point = vertex[valid], end_tri[valid], end_point[valid]
    d0, n1, l1 = d0[valid], n1[valid], l1[valid]
    if not len(vertex):
        return 0
    normal = n1/l1[:,None]*np.sign(d0)[:,None]
    depth = np.sum((end_point-end_tri[:,0])*normal,axis=1)
    correction = normal*np.maximum(clearance-depth,0)[:,None]
    delta = np.zeros_like(points)
    degree = np.zeros(len(points))
    np.add.at(delta,vertex,correction)
    np.add.at(degree,vertex,1)
    points += delta/np.maximum(degree[:,None],1)
    return len(vertex)

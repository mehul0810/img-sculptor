"""Extract the closed hand from the CC0 MakeHuman base mesh.

Usage: python tools/prepare_hand.py /path/to/base.obj output.npz
Input: makehumancommunity/makehuman makehuman/data/3dobjs/base.obj
SHA256 8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c
"""
import sys
from pathlib import Path
import numpy as np
import trimesh

vertices = []
quads = []
group = ""
for line in Path(sys.argv[1]).read_text().splitlines():
    fields = line.split()
    if not fields:
        continue
    if fields[0] == "v":
        vertices.append([float(n) for n in fields[1:4]])
    elif fields[0] == "g":
        group = fields[1]
    elif fields[0] == "f" and group == "body":
        quads.append([int(f.split("/")[0]) - 1 for f in fields[1:]])
vertices = np.array(vertices)
quads = np.asarray(quads)
# Cut at the distal forearm, before the thumb branches from the palm.
axis = np.array([1.18, -1.04, 1.62])
axis /= np.linalg.norm(axis)
origin = np.array([4.30, 2.48, 1.72])
distance = (vertices-origin) @ axis
selected = quads[np.all(distance[quads] > -.20, axis=1)
                 & np.all(vertices[quads, 0] > 3., axis=1)]
triangles = np.concatenate([selected[:, [0, 1, 2]], selected[:, [0, 2, 3]]])
mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=True)
edges, counts = np.unique(np.sort(mesh.edges, axis=1), axis=0, return_counts=True)
boundary = edges[counts == 1]
degree = np.bincount(boundary.ravel(), minlength=len(mesh.vertices))
assert len(boundary) and np.all(degree[degree > 0] == 2)
# Cap the forearm with a fan. Reverse boundary orientation by using the
# orientation present in its adjacent triangle before normal correction.
edge_set = {tuple(edge) for edge in boundary}
oriented = []
for face in mesh.faces:
    for a, b in zip(face, np.roll(face, -1)):
        if tuple(sorted((a, b))) in edge_set:
            oriented.append((b, a))
assert len(oriented) == len(boundary)
center = mesh.vertices[np.unique(boundary)].mean(axis=0)
out_verts = np.vstack((mesh.vertices, center))
out_faces = np.vstack((mesh.faces, np.array([[a, b, len(mesh.vertices)] for a, b in oriented])))
mesh = trimesh.Trimesh(vertices=out_verts, faces=out_faces, process=False)
mesh.fix_normals()
assert mesh.is_volume and mesh.body_count == 1
# Basis uses joint-centre directions from the same CC0 source. The first axis
# points indexward, the second from the wrist toward the fingers.
longitudinal = np.array([4.7841375, 1.302775, 3.0146875]) - np.array([4.31185, 2.4518125, 1.75655])
longitudinal /= np.linalg.norm(longitudinal)
across = np.array([4.52965, 1.5890875, 3.1943125]) - np.array([4.856825, 1.2893, 2.35275])
across -= np.dot(across, longitudinal) * longitudinal
across /= np.linalg.norm(across)
normal = np.cross(across, longitudinal)
local = (mesh.vertices-center) @ np.stack([across, longitudinal, normal], axis=1)
# Flatten the trimmed forearm rim onto a plane inside the jacket cuff.
local[np.unique(boundary), 1] *= .15
local[-1, 1] = 0
local /= local[:, 1].max()
np.savez_compressed(sys.argv[2], vertices=local.astype(np.float32), faces=mesh.faces.astype(np.int32))

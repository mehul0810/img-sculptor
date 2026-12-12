"""Rebuild the packaged head from the two CC0 data files listed in anatomy.md.

Run from the checkout with the development dependencies installed. No source
mesh, texture pack, third-party application or network is needed at runtime.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull


def subdivide(vertices, faces):
    """One Catmull-Clark step on a quad surface. Keep its neck border fixed."""
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    pairs = np.sort(np.column_stack((a, b)), axis=1)
    edges, index, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    midpoints = vertices[edges].mean(1)
    centers = vertices[faces].mean(1)
    at_edges = 2 * midpoints
    np.add.at(at_edges, index, centers.repeat(4, axis=0))
    at_edges /= (2 + counts[:, None])
    degree = np.bincount(a)[:, None]
    total = np.zeros_like(vertices)
    np.add.at(total, a, centers.repeat(4, axis=0) + 2*midpoints[index])
    updated = ((degree-3)*vertices + total/degree)/degree
    boundary = edges[counts == 1]
    updated[boundary] = vertices[boundary]
    ids = index.reshape(-1, 4) + len(vertices)
    quads = np.stack((faces, ids, np.broadcast_to(np.arange(len(faces))[:, None]
                      + len(vertices) + len(edges), faces.shape), np.roll(ids, 1, axis=1)), axis=2)
    return np.vstack((updated, at_edges, centers)), quads.reshape(-1, 4)


def close_neck(points, quads):
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    _, first, n = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    rim = edges[first[n == 1]]
    center = points[rim[:, 0]].mean(0)
    center[1] = 5.87
    cap = np.column_stack((rim[:, 1], rim[:, 0], np.full(len(rim), len(points))))
    return np.vstack((points, center)), np.vstack((quads[:, [0,1,2]], quads[:, [0,2,3]], cap))


def prepare(obj, albedo, destination):
    if (sha256(obj.read_bytes()).hexdigest() != '8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c'
            or sha256(albedo.read_bytes()).hexdigest() != 'b2a6ac8cd4f9febdb447368e29c76cd68410bb66e46d9dcfa2d5f75126eea8fc'):
        raise ValueError("Expected the exact hm08 mesh and diffuse map listed in anatomy.md")
    points, texcoords, faces, charts = [], [], [], []
    group = None
    for line in obj.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'v':
            points.append(fields[1:])
        elif fields[0] == 'vt':
            texcoords.append(fields[1:])
        elif fields[0] == 'g':
            group = fields[1]
        elif fields[0] == 'f' and group == 'body':
            corner = [entry.split('/') for entry in fields[1:]]
            faces.append([int(v[0])-1 for v in corner])
            charts.append([int(v[1])-1 for v in corner])
    p = np.asarray(points, float)
    faces = np.asarray(faces)
    select = p[faces, 1].min(1) > 5.90
    ids, q = np.unique(faces[select], return_inverse=True)
    q = q.reshape(-1, 4)
    head = p[ids]
    st = np.asarray(texcoords, float)[np.asarray(charts)[select]]
    # Retain just the continuous external facial chart. Collapse the inner
    # socket and mouth charts to nearby dark texels, and nape to plain skin.
    external = (st[:,:,0] > .61) & (st[:,:,1] > .15)
    uv = np.full((len(head), 2), [.50, .01])
    eye = (head[:,1] > 7.) & (head[:,2] > 1.)
    uv[eye] = np.column_stack((.5+.1*np.sign(head[eye,0]), np.full(eye.sum(), .51)))
    mouth = (head[:,1] < 7.) & (head[:,2] > .9)
    uv[mouth] = [.50, .267]
    s, t = st[external].T
    uv[q[external]] = np.column_stack((.5+(t-.483)*2048/700, 1-(s-.70)*2048/576))
    # Keep posterior and ear vertices on neutral skin rather than stretching
    # the ear pigment to the entire back of the neck.
    uv[:,0] = np.clip(uv[:,0], .025, .975)
    uv[head[:,2] < .33,1] = .005
    uv[head[:,2] < .16,0] = .50
    uv[:,1] = np.clip(uv[:,1], .005, .995)
    # Store a convex support surface for the scalp without protruding ears.
    skull = head[(head[:,1] > 6.53) & (np.abs(head[:,0]) < .77)
                 & ((head[:,1] > 7.48) | (head[:,2] < 1.27))]
    planes = ConvexHull(skull).equations
    data = dict(scalp=planes.astype('f4'))
    verts = np.column_stack((head, uv))
    for detail in ('base', 'smooth'):
        if detail == 'smooth':
            verts, q = subdivide(verts, q)
        v, f = close_neck(verts, q)
        data[detail] = v.astype('f4')
        data[detail+'_faces'] = f.astype('u2')
    rows, cols = np.indices((576, 700))
    u = .70 + rows/2048
    v = .483 + (cols-349.5)/2048
    tex = np.asarray(Image.open(albedo).convert("RGB"))
    data['pigment'] = tex[((1-v)*2048).astype(int), (u*2048).astype(int)]
    np.savez_compressed(destination, **data)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), Path('src/img_sculptor/resources/head.npz'))

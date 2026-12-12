"""Connect the jacket and sleeves using their existing indexed boundaries."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import trimesh


def _boundary(faces):
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(directed, axis=1)
    _, inv, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inv] == 1]
    if len(boundary) < 3 or len(np.unique(boundary[:, 0])) != len(boundary):
        raise ValueError("Unable to determine garment boundary.")
    successor = {int(a): int(b) for a, b in boundary}
    loop = [int(boundary[0, 0])]
    for _ in range(len(boundary)-1):
        loop.append(successor[loop[-1]])
    if successor[loop[-1]] != loop[0] or len(set(loop)) != len(loop):
        raise ValueError("Garment boundary is not a simple loop.")
    return np.asarray(loop)


def _bridge(first, second, vertices):
    """Stitch differently sampled loops without duplicating seam vertices."""
    second = second[::-1]
    second = np.roll(second, -int(np.argmin(np.linalg.norm(vertices[second]-vertices[first[0]], axis=1))))
    def lengths(loop):
        values = np.linalg.norm(vertices[np.roll(loop, -1)]-vertices[loop], axis=1)
        if np.min(values) <= 1e-9:
            raise ValueError("Collapsed garment boundary edge.")
        return np.r_[0., np.cumsum(values)]/values.sum()
    a, b = lengths(first), lengths(second)
    i = j = 0
    faces = []
    while i < len(first) or j < len(second):
        if i < len(first) and (j == len(second) or a[i+1] <= b[j+1]):
            faces.append([first[i%len(first)], first[(i+1)%len(first)], second[j%len(second)]])
            i += 1
        else:
            faces.append([first[i%len(first)], second[(j+1)%len(second)], second[j%len(second)]])
            j += 1
    return np.asarray(faces)


def connect_sleeves(mesh, entries, shell_cols, panels, height):
    """Open each fitted recess and sew it to the corresponding sleeve root.

    Grid indices are preserved. Sleeve UVs blend into the opening. A central grid cell becomes
    an arm opening, and the remaining patch is redistributed over a shaped
    annulus. The sleeve root cap is replaced by a bridge between the two loops.
    The former cap center subdivides one bridge face so every vertex stays used.
    """
    vertices = np.asarray(mesh.vertices).copy()
    faces = np.asarray(mesh.faces).copy()
    uv = mesh.visual.uv.copy()
    panel = {item[0]: item for item in panels}
    for entry in entries:
        side = entry['side']
        low, high, first, last = (entry[k] for k in ('low', 'high', 'first', 'last'))
        mapping = dict(entry['boundary'])
        # Build a surface whose outer ring coincides with the recessed wall.
        rows = np.arange(low, high+1)
        cols = np.arange(first, last+1)
        indices = rows[:, None]*shell_cols+cols[None, :]
        patch = vertices[indices].copy()
        for (r, c), idx in np.ndenumerate(indices):
            if int(idx) in mapping:
                patch[r, c] = vertices[mapping[int(idx)]]
        interpolator = RegularGridInterpolator((rows, cols), patch)
        center_r = (low+high)//2+.5
        center_c = (first+last)//2+.5
        # The aperture sits within the original underarm patch, around the
        # sleeve root. Elliptical dimensions scale with figure height.
        sleeve = panel['sleeve_'+side]
        start, count, n = sleeve[1], sleeve[2], sleeve[3]
        root = vertices[start:start+n]
        root_center = root.mean(axis=0)
        cap_y = min(float(root_center[1]-.018*height/1.7), float(patch[-1,:,1].mean()-.023*height/1.7))
        center = np.array([float(patch[:, :, 0].mean()), cap_y, float(patch[:, :, 2].mean())])
        sign = 1 if side == 'L' else -1
        y_radius, z_radius = .019*height/1.7, .025*height/1.7
        for r in range(low+1, high):
            for c in range(first+1, last):
                u, v = 2*(r-center_r), 2*(c-center_c)
                radius = max(abs(u), abs(v))
                if radius < 1:
                    raise ValueError("Armhole center does not align to grid cells.")
                direction = np.array([u, v])/radius
                distance_to_edge = min((high-center_r)/direction[0] if direction[0]>0 else
                                       (low-center_r)/direction[0] if direction[0]<0 else np.inf,
                                       (last-center_c)/direction[1] if direction[1]>0 else
                                       (first-center_c)/direction[1] if direction[1]<0 else np.inf)
                edge = interpolator([center_r+direction[0]*distance_to_edge,
                                     center_c+direction[1]*distance_to_edge])
                t = np.clip((radius*.5-.5)/max(distance_to_edge-.5, 1e-9), 0, 1)
                inner = center+np.array([0, y_radius*direction[0], -sign*z_radius*direction[1]])
                vertices[r*shell_cols+c] = (1-t)*inner+t*edge
        r, c = int(center_r-.5), int(center_c-.5)
        quad = np.array([r*shell_cols+c, r*shell_cols+c+1,
                         (r+1)*shell_cols+c+1, (r+1)*shell_cols+c])
        selected = np.all(np.isin(faces, quad), axis=1)
        removed = faces[selected]
        if len(removed) != 2:
            raise ValueError("Expected two triangles at armhole center.")
        hole = _boundary(removed)
        root_center_id = start+count*n
        fan_mask = np.any(faces == root_center_id, axis=1)
        fan = faces[fan_mask]
        if len(fan) != n:
            raise ValueError("Expected a capped sleeve root.")
        root_loop = _boundary(fan)
        faces = faces[~(selected|fan_mask)]
        bridge = _bridge(hole, root_loop, vertices)
        # The old cap center becomes a real vertex of the new seam.
        face = bridge[0]
        vertices[root_center_id] = vertices[face].mean(axis=0)
        # The root and the armhole previously used opposite ends of the
        # jacket chart. Interpolate locally across the seam and ease back
        # into the sleeve chart over the first few rings.
        anchor = uv[quad].mean(axis=0)
        blend = np.linspace(.87, 0., max(5, count//9))[:, None, None]
        rings = uv[start:start+len(blend)*n].reshape(-1, n, 2)
        rings += blend*(anchor-rings)
        uv[root_center_id] = uv[face].mean(axis=0)
        replacement = np.array([[face[0], face[1], root_center_id],
                                [face[1], face[2], root_center_id],
                                [face[2], face[0], root_center_id]])
        faces = np.vstack((faces, bridge[1:], replacement))
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    result.visual = trimesh.visual.TextureVisuals(uv=uv, material=mesh.visual.material)
    result.metadata.update(mesh.metadata)
    return result

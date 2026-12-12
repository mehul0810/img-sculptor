"""Closed jacket edge geometry and recessed sleeve-entry openings."""
from __future__ import annotations

import numpy as np
import trimesh


def jacket_edges(mesh, uv, rings, section_y, shoulder, height):
    """Add thin folded hems and two recessed sleeve entries to the shell.

    The outer grid and both original cap vertices stay in place in the vertex
    array. The sleeves remain separately skinned closed components that enter
    the recesses. The recesses close inside the torso to keep the exported
    layered mesh watertight. Their edges are not welded to sleeve vertices.
    """
    rows, cols = rings.shape[:2]
    base = rows*cols
    vertices = list(np.asarray(mesh.vertices, dtype=float))
    coords = list(np.asarray(uv, dtype=float))
    faces = np.asarray(mesh.faces, dtype=int)
    appended = base+2
    if len(vertices) != appended or cols % 4:
        raise ValueError("Expected a capped regular jacket grid.")
    keep = np.ones(len(faces), dtype=bool)
    extra = []
    scale = height/1.7

    # Replace each flat end-cap fan with a short folded lip and a recessed
    # fan. The rim is geometric, not a material-only normal-map effect.
    for row, center, interior in ((0, base, 1), (rows-1, base+1, -1)):
        outer = np.arange(row*cols, (row+1)*cols)
        touching = np.any(faces == center, axis=1)
        fan = faces[touching]
        if len(fan) != cols:
            raise ValueError("Invalid jacket cap topology.")
        keep &= ~touching
        average = rings[row].mean(axis=0)
        lip = rings[row].copy()
        lip[:, (0, 2)] += .002*scale*(average[(0, 2),]-lip[:, (0, 2)]) / np.maximum(
            np.linalg.norm(average[(0, 2),]-lip[:, (0, 2)], axis=1, keepdims=True), 1e-9)
        lip[:, 1] += interior*.003*scale
        inner = np.arange(len(vertices), len(vertices)+cols)
        vertices.extend(lip)
        coords.extend(np.asarray(uv)[outer])
        mapping = {int(old): int(new) for old, new in zip(outer, inner)}
        for face in fan:
            # Reuse the original oriented cap edge so winding stays correct.
            edge = [int(v) for v in face if v != center]
            a, b = edge
            if list(face).index(center) == 1:
                a, b = b, a
            ai, bi = mapping[a], mapping[b]
            extra.extend(([a, b, bi], [a, bi, ai], [center, ai, bi]))

    # Remove a small patch of outer jacket on each side. Its perimeter is
    # bridged to an inset copy, then closed by an interior fan. The resulting
    # inlet follows the actual fitted shell and overlaps the sleeve cap.
    low = int(np.searchsorted(section_y, shoulder-.058*height))
    high = int(np.searchsorted(section_y, shoulder-.006*height))
    low = max(1, min(low, rows-4))
    high = max(low+2, min(high, rows-2))
    half_width = max(2, round(cols*.055))
    entries = []
    for sign, middle in ((-1, cols//4), (1, 3*cols//4)):
        first, last = middle-half_width, middle+half_width
        rr = np.arange(low, high+1)[:, None]
        cc = np.arange(first, last+1)[None, :]
        allowed = np.zeros(base+2, dtype=bool)
        allowed[(rr*cols+cc).ravel()] = True
        selected = np.all(allowed[faces], axis=1)
        removed = faces[selected]
        keep &= ~selected
        directed = np.vstack((removed[:, [0, 1]], removed[:, [1, 2]], removed[:, [2, 0]]))
        undirected = np.sort(directed, axis=1)
        _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
        boundary = directed[counts[inverse] == 1]
        if len(boundary) != 2*((high-low)+(last-first)):
            raise ValueError("Could not form the sleeve opening boundary.")
        ids = np.unique(boundary)
        inner = np.arange(len(vertices), len(vertices)+len(ids))
        inner_points = np.asarray(vertices)[ids].copy()
        inner_points[:, 0] -= sign*.055*scale
        vertices.extend(inner_points)
        coords.extend(np.asarray(coords)[ids])
        mapping = {int(old): int(new) for old, new in zip(ids, inner)}
        entries.append({"side": "L" if sign > 0 else "R", "low": low, "high": high,
                        "first": first, "last": last,
                        "boundary": [[int(k), int(v)] for k, v in mapping.items()]})
        # Retain every original grid vertex. The interior patch is shifted to
        # the back of the recess and reused as its cap, while perimeter copies
        # allow a proper side wall. This also gives every vertex a valid normal.
        interior = np.setdiff1d(np.unique(removed), ids)
        for index in interior:
            point = np.array(vertices[index], copy=True)
            point[0] -= sign*.055*scale
            vertices[index] = point
        extra.extend([[mapping.get(int(v), int(v)) for v in face] for face in removed])
        for a, b in boundary:
            ai, bi = mapping[int(a)], mapping[int(b)]
            extra.extend(([a, b, bi], [a, bi, ai]))
    result = trimesh.Trimesh(vertices=np.asarray(vertices),
                             faces=np.vstack((faces[keep], np.asarray(extra))),
                             process=False)
    result.fix_normals()
    result.metadata.update(mesh.metadata)
    result.metadata["shell_rim"] = [appended, len(vertices)]
    result.metadata["sleeve_entries"] = entries
    return result, np.asarray(coords)

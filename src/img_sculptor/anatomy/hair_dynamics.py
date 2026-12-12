"""Bounded guide-strand motion for a tied hairstyle.

The solvers use equal-mass particles, fixed roots, gravity, velocity damping,
rest-shape stiffness and segment-length constraints. The grouped solver
includes an ellipsoid head proxy and optional particle contacts between
individual guides. Positions and offsets are in metres, and time is in seconds.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def simulate_guides(rest_paths, root_offsets, dt, *, gravity=(0., -9.81, 0.),
                    damping=.08, stiffness=.0005, substeps=4, iterations=12):
    """Return guide positions at each root offset, including the initial frame.

    ``rest_paths`` is (guides, points, 3); ``root_offsets`` is (frames, 3),
    a shared translation in world space. The first frame equals the translated
    input shape. Roots remain attached, while the remaining points respond to
    subsequent root movement and gravity. Results are deterministic and do not
    mutate the inputs. Callers should sample a whole motion from its beginning.
    """
    rest = np.asarray(rest_paths, dtype=float)
    offsets = np.asarray(root_offsets, dtype=float)
    g = np.asarray(gravity, dtype=float)
    if rest.ndim != 3 or rest.shape[2] != 3 or rest.shape[0] < 1 or rest.shape[1] < 2:
        raise ValueError('rest_paths must have shape (guides, at least two points, 3)')
    if offsets.ndim != 2 or offsets.shape[1] != 3 or len(offsets) < 1:
        raise ValueError('root_offsets must have shape (frames, 3)')
    if (g.shape != (3,) or not np.isfinite(rest).all() or not np.isfinite(offsets).all()
            or not np.isfinite(g).all() or not np.isfinite(dt) or dt <= 0
            or dt > .1 or not 0 <= damping < 1 or not 0 <= stiffness <= 1
            or not isinstance(substeps, int) or not 1 <= substeps <= 32
            or not isinstance(iterations, int) or not 1 <= iterations <= 64):
        raise ValueError('invalid simulation parameters')
    lengths = np.linalg.norm(np.diff(rest, axis=1), axis=2)
    if np.any(lengths < 1e-8):
        raise ValueError('guide segments must have nonzero length')
    result = np.empty((len(offsets), *rest.shape), dtype=float)
    pos = rest + offsets[0]
    previous = pos.copy()
    result[0] = pos
    h = dt/substeps
    for frame in range(1, len(offsets)):
        for sub in range(substeps):
            offset = offsets[frame-1] + (offsets[frame]-offsets[frame-1]) * ((sub+1)/substeps)
            target = rest + offset
            current = pos.copy()
            pos += (pos-previous)*(1-damping) + g*h*h
            previous = current
            pos[:, 1:] += stiffness*(target[:, 1:]-pos[:, 1:])
            pos[:, 0] = target[:, 0]
            # Adjacent links are solved sequentially so root attachment is
            # respected even for short guides and large root accelerations.
            for _ in range(iterations):
                for j in range(rest.shape[1]-1):
                    delta = pos[:, j+1] - pos[:, j]
                    length = np.linalg.norm(delta, axis=1)
                    correction = delta*((length-lengths[:, j])/np.maximum(length, 1e-12))[:, None]
                    if j:
                        pos[:, j] += .5*correction
                        pos[:, j+1] -= .5*correction
                    else:
                        pos[:, j+1] -= correction
                pos[:, 0] = target[:, 0]
        result[frame] = pos
    return result


def deform_tail_vertices(vertices, rest_guide, posed_guide):
    """Deform tail vertices by the interpolated offset of their nearest link.

    Supply only the tail vertices, including any attached strand geometry.
    Vertices keep their local offset from the rest guide. The returned positions
    are suitable for conversion to morph-target deltas by subtracting ``vertices``.
    This translation-only mapping does not rotate cross sections or collide.
    """
    verts = np.asarray(vertices, dtype=float)
    rest = np.asarray(rest_guide, dtype=float)
    posed = np.asarray(posed_guide, dtype=float)
    if (verts.ndim != 2 or verts.shape[1] != 3 or rest.ndim != 2 or rest.shape[1] != 3
            or len(rest) < 2 or posed.shape != rest.shape or not np.isfinite(verts).all()
            or not np.isfinite(rest).all() or not np.isfinite(posed).all()):
        raise ValueError('invalid vertices or guide positions')
    links = np.diff(rest, axis=0)
    lengths2 = np.sum(links*links, axis=1)
    if np.any(lengths2 < 1e-16):
        raise ValueError('guide segments must have nonzero length')
    # Bound temporary storage for high-density strand meshes.
    result = np.empty_like(verts)
    for start in range(0, len(verts), 16384):
        block = verts[start:start+16384]
        q = block[:, None, :] - rest[None, :-1, :]
        t = np.clip(np.einsum('nsi,si->ns', q, links)/lengths2, 0, 1)
        residual = q - t[..., None]*links
        index = np.argmin(np.sum(residual*residual, axis=2), axis=1)
        fraction = t[np.arange(len(block)), index, None]
        delta = posed-rest
        result[start:start+len(block)] = block + delta[index]*(1-fraction) + delta[index+1]*fraction
    return result


def simulate_grouped_guides(rest_paths, head_transforms, dt, *, head_center, head_radii,
                            gravity=(0., -9.81, 0.), damping=.075, stiffness=.006,
                            substeps=4, iterations=12, clearance=.001, forward_limit=None,
                            fiber_radius=0., contact_stats=None):
    """Integrate separate guides attached to a moving, rotating head.

    The head collision surface is an ellipsoid in the rest frame. Roots stay
    attached while other points project outside the moving ellipsoid. If
    fiber_radius is positive, nonadjacent particles of different guides repel
    within twice that radius. Guide 0 is the solid core and is excluded.
    Contact is sampled at guide particles, so crossing segments can be missed.
    """
    rest = np.asarray(rest_paths, float)
    matrices = np.asarray(head_transforms, float)
    center, radii = np.asarray(head_center, float), np.asarray(head_radii, float)
    g = np.asarray(gravity, float)
    if (rest.ndim != 3 or rest.shape[-1] != 3 or rest.shape[0] < 1 or rest.shape[1] < 2
            or matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or len(matrices) < 1
            or center.shape != (3,) or radii.shape != (3,) or g.shape != (3,)
            or np.any(radii <= 0) or not 0 < dt <= .1 or not 0 <= damping < 1
            or not 0 <= stiffness <= 1 or type(substeps) is not int or not 1 <= substeps <= 32
            or type(iterations) is not int or not 1 <= iterations <= 64
            or not np.isfinite(clearance) or clearance < 0
            or not np.isfinite(fiber_radius) or not 0 <= fiber_radius <= .005
            or (forward_limit is not None and
                (not np.isfinite(forward_limit) or forward_limit < 0))
            or any(not np.isfinite(a).all() for a in (rest, matrices, center, radii, g))):
        raise ValueError('Invalid guide, collision ellipsoid or simulation parameters.')
    rotation = matrices[:, :3, :3]
    if (not np.allclose(rotation @ np.swapaxes(rotation, 1, 2), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
            or not np.allclose(matrices[:, 3], [0, 0, 0, 1])):
        raise ValueError('Head transforms must be rigid and right-handed.')
    lengths = np.linalg.norm(np.diff(rest, axis=1), axis=2)
    if np.any(lengths < 1e-8):
        raise ValueError('Guide segments must have nonzero length.')
    def target(matrix):
        return rest @ matrix[:3, :3].T + matrix[:3, 3]
    pos = target(matrices[0])
    previous = pos.copy()
    result = np.empty((len(matrices), *rest.shape))
    result[0] = pos
    h = dt/substeps
    radius = radii + clearance
    contacts = 0
    max_pairs = 0
    for frame in range(1, len(matrices)):
        for sub in range(substeps):
            blend = (sub+1)/substeps
            matrix = matrices[frame-1]*(1-blend) + matrices[frame]*blend
            u, _, vt = np.linalg.svd(matrix[:3, :3])
            matrix[:3, :3] = u@vt
            want = target(matrix)
            current = pos.copy()
            pos += (pos-previous)*(1-damping) + g*h*h
            previous = current
            pos[:, 1:] += stiffness*(want[:, 1:]-pos[:, 1:])
            # Build a conservative candidate set once per substep. Subsequent
            # distance projections use the current points.  Roots and the
            # opaque core are excluded from strand-to-strand contacts.
            first = rest.shape[1]
            particle = pos[1:, 1:].reshape(-1, 3)
            if fiber_radius and len(particle) > 1:
                pairs = cKDTree(particle).query_pairs(4*fiber_radius, output_type='ndarray')
                if len(pairs):
                    pairs = pairs[pairs[:, 0]//(first-1) != pairs[:, 1]//(first-1)]
            else:
                pairs = np.empty((0, 2), dtype=int)
            max_pairs = max(max_pairs, len(pairs))
            for _ in range(iterations):
                pos[:, 0] = want[:, 0]
                for j in range(rest.shape[1]-1):
                    d = pos[:, j+1] - pos[:, j]
                    length = np.linalg.norm(d, axis=1)
                    correction = d*((length-lengths[:, j])/np.maximum(length, 1e-12))[:, None]
                    if j:
                        pos[:, j] += .5*correction
                        pos[:, j+1] -= .5*correction
                    else:
                        pos[:, j+1] -= correction
                pos[:, 0] = want[:, 0]
                # Project each free particle out of the head proxy.
                local = (pos[:, 1:]-matrix[:3, 3]) @ matrix[:3, :3]
                if forward_limit is not None:
                    local[:, :, 2] = np.minimum(local[:, :, 2], rest[:, 1:, 2] + forward_limit)
                scaled = (local-center)/radius
                distance = np.linalg.norm(scaled, axis=-1, keepdims=True)
                direction = np.divide(scaled, distance, out=np.zeros_like(scaled), where=distance>1e-10)
                direction[..., 2] = np.where(distance[..., 0] <= 1e-10, -1., direction[..., 2])
                local = center + np.where(distance < 1, direction, scaled)*radius
                pos[:, 1:] = local @ matrix[:3, :3].T + matrix[:3, 3]
                if len(pairs):
                    particle = pos[1:, 1:].reshape(-1, 3)
                    a, b = pairs.T
                    delta = particle[a]-particle[b]
                    distance = np.linalg.norm(delta, axis=1)
                    active = distance < 2*fiber_radius
                    if active.any():
                        a, b, delta, distance = a[active], b[active], delta[active], distance[active]
                        # A deterministic direction avoids a division by zero
                        # when two guides happen to occupy the same point.
                        same = distance < 1e-12
                        delta[same] = np.column_stack((np.ones(same.sum()), np.zeros((same.sum(), 2))))
                        delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
                        correction = .35*delta*(2*fiber_radius-distance)[:, None]
                        accum = np.column_stack([np.bincount(a, c, len(particle))-
                                                 np.bincount(b, c, len(particle)) for c in correction.T])
                        degree = np.bincount(np.r_[a,b], minlength=len(particle))
                        particle += accum/np.maximum(degree[:, None], 1)
                        pos[1:, 1:] = particle.reshape(pos[1:, 1:].shape)
                        contacts += int(active.sum())
        result[frame] = pos
    if contact_stats is not None:
        contact_stats.update(projected_pairs=contacts, max_candidate_pairs=max_pairs,
                             fiber_radius_m=float(fiber_radius))
    return result

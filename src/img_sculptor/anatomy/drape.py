"""A small, bounded rest-pose cloth relaxation for gridded garment panels.

The contact surface is an inferred, inset tube around each supplied centreline.
It is a local fitting proxy, not a reconstructed body or an animation solver.
"""
from __future__ import annotations

import numpy as np


def relax_tube(rings, pinned, *, inset, max_displacement, gravity=0.00010, steps=22):
    """Relax closed rings under gravity with edge constraints and proxy contact.

    ``rings`` has shape (length, circumference, 3), and ``pinned`` has one
    boolean for each ring. Structural and shear lengths come from the input.
    The radial contact planes are inset from that input around each ring's
    centre. Displacement is bounded to keep attachments and hardware stable.
    Returns a fresh array, never mutating the input.
    """
    base = np.asarray(rings, dtype=float)
    if base.ndim != 3 or base.shape[2] != 3 or min(base.shape[:2]) < 3:
        raise ValueError("rings must have shape (at least 3, at least 3, 3)")
    pin = np.asarray(pinned, dtype=bool)
    if pin.shape != (len(base),):
        raise ValueError("pinned must have one value per ring")
    if not np.isfinite(base).all() or inset < 0 or max_displacement < 0:
        raise ValueError("nonfinite coordinates or negative limits")
    pos = base.copy()
    centers = base.mean(axis=1, keepdims=True)
    radial = base - centers
    lengths = np.linalg.norm(radial, axis=2, keepdims=True)
    unit = radial / np.maximum(lengths, 1e-10)
    # Supporting planes prevent particles from entering the inset tube proxy.
    min_radius = np.maximum(lengths - inset, 0)
    rests = [np.linalg.norm(base[1:] - base[:-1], axis=2),
             np.linalg.norm(np.roll(base, -1, axis=1)-base, axis=2),
             np.linalg.norm(np.roll(base[1:], -1, axis=1)-base[:-1], axis=2),
             np.linalg.norm(np.roll(base[1:], 1, axis=1)-base[:-1], axis=2)]
    for _ in range(steps):
        pos[~pin, :, 1] -= gravity
        for _ in range(8):
            delta = np.zeros_like(pos)
            count = np.zeros(pos.shape[:2] + (1,))
            for shift, rest, weight in ((None, rests[0], 1.0), (0, rests[1], 1.0),
                                         (1, rests[2], .55), (-1, rests[3], .55)):
                if shift == 0:
                    d = np.roll(pos, -1, axis=1)-pos
                    dist = np.linalg.norm(d, axis=2)
                    corr = .5*weight*((dist-rest)/np.maximum(dist, 1e-10))[..., None]*d
                    delta += corr - np.roll(corr, 1, axis=1)
                    count += 2*weight
                else:
                    d = (pos[1:] if shift is None else np.roll(pos[1:], -shift, axis=1))-pos[:-1]
                    dist = np.linalg.norm(d, axis=2)
                    corr = .5*weight*((dist-rest)/np.maximum(dist, 1e-10))[..., None]*d
                    delta[:-1] += corr
                    delta[1:] -= corr if shift is None else np.roll(corr, shift, axis=1)
                    count[:-1] += weight
                    count[1:] += weight
            pos += delta/np.maximum(count, 1)
            depth = np.sum((pos-centers)*unit, axis=2, keepdims=True)
            pos += np.maximum(min_radius-depth, 0)*unit
            diff = pos-base
            dist = np.linalg.norm(diff, axis=2, keepdims=True)
            pos = base + diff*np.minimum(1, max_displacement/np.maximum(dist, 1e-10))
            pos[pin] = base[pin]
    return pos

"""Closed anatomical hand surface derived from the CC0 MakeHuman base mesh."""

from functools import lru_cache
from importlib.resources import files

import numpy as np
import trimesh


@lru_cache(maxsize=1)
def _template():
    resource = files("img_sculptor").joinpath("resources", "hand.npz")
    with resource.open("rb") as source, np.load(source, allow_pickle=False) as data:
        return data["vertices"].copy(), data["faces"].copy()


def build_hand(wrist, elbow, height, side):
    """Place a modeled hand at the wrist, with its thumb forward.

    The shape is a fixed prior, not a measurement from reference imagery.
    Both hands share a mirrored template and follow the forearm direction.
    """
    vertices, faces = _template()
    direction = np.asarray(wrist) - np.asarray(elbow)
    direction /= np.linalg.norm(direction)
    direction += .65 * abs(direction[1]) * np.array([0., -1., 0.])
    direction /= np.linalg.norm(direction)
    # Thumb and index point forward. Project forward into the plane normal to
    # the forearm, allowing the orientation to work for hanging and T poses.
    across = np.array([0., 0., 1.])
    across -= np.dot(across, direction) * direction
    if np.linalg.norm(across) < 1e-6:
        across = np.array([1., 0., 0.])
        across -= np.dot(across, direction) * direction
    across /= np.linalg.norm(across)
    normal = np.cross(across, direction)
    # Mirroring the thickness keeps handedness correct on opposite arms.
    normal *= 1. if side == "L" else -1.
    length = .165 * float(height) / 1.7
    local = vertices.copy() * length
    # The source mesh uses spread fingers. A modest narrowing gives a relaxed
    # hanging pose while preserving the individual fingers and thumb.
    bend = np.clip((vertices[:, 1]-.46)/.54, 0, 1)
    local[:, 0] *= .84-.32*bend
    local[:, 2] -= .153*length*bend**2
    local[:, 1] -= .045*length*bend**3
    world = (np.asarray(wrist) - direction*.012*height/1.7
             + local[:, 0, None]*across + local[:, 1, None]*direction
             + local[:, 2, None]*normal)
    mesh = trimesh.Trimesh(vertices=world, faces=faces.copy(), process=False)
    if mesh.volume < 0:
        mesh.invert()
    # Cylindrical coordinates supply generic skin color, not an image of a
    # person. The atlas folds its seam to preserve local UV interpolation.
    u = (.5 + np.arctan2(local[:, 0], local[:, 2])/(2*np.pi)) % 1
    v = np.clip(local[:, 1]/length, 0, 1)
    return mesh, np.column_stack((u, v))

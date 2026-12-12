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


def hand_coordinates(vertices, wrist, elbow, height, side):
    """Place a modeled hand at the wrist, with its thumb forward.

    The shape is a fixed prior, not a measurement from reference imagery.
    Both hands share a mirrored template and follow the forearm direction.
    """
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
    return world, local, length


def build_hand(wrist, elbow, height, side):
    vertices, faces = _template()
    world, local, length = hand_coordinates(vertices, wrist, elbow, height, side)
    mesh = trimesh.Trimesh(vertices=world, faces=faces.copy(), process=False)
    if mesh.volume < 0:
        mesh.invert()
    # Cylindrical coordinates supply generic skin color, not an image of a
    # person. The atlas folds its seam to preserve local UV interpolation.
    u = (.5 + np.arctan2(local[:, 0], local[:, 2])/(2*np.pi)) % 1
    v = np.clip(local[:, 1]/length, 0, 1)
    return mesh, np.column_stack((u, v))


def hand_skeleton(wrist, elbow, height, side):
    """Build small bone guides inside the shared hand template.

    The paths follow the template's finger center lines. These guides are
    stylized and do not reconstruct a person's individual hand bones.
    """
    from img_sculptor.anatomy.skeleton import _bone_capsule, _ellipsoid

    # Template-space cross sections, sampled from the closed hand surface.
    # Each non-thumb path has a metacarpal and three phalanges.
    paths = [
        [[-.09,.22,.04],[-.19,.58,.062],[-.216,.65,.049],[-.234,.70,.038],[-.244,.75,.027]],
        [[-.035,.22,.04],[-.083,.62,.083],[-.105,.69,.088],[-.126,.79,.074],[-.145,.90,.061]],
        [[.02,.22,.04],[.027,.62,.073],[.023,.71,.082],[.018,.83,.065],[.015,.95,.052]],
        [[.075,.22,.04],[.157,.62,.066],[.181,.70,.066],[.198,.81,.039],[.211,.90,.023]],
        [[.095,.22,.00],[.281,.45,-.109],[.318,.50,-.137],[.355,.57,-.16]],
    ]
    pieces = []
    length = .165 * float(height) / 1.7
    for path in paths:
        points, _, _ = hand_coordinates(np.asarray(path), wrist, elbow, height, side)
        for index, (a, b) in enumerate(zip(points, points[1:])):
            pieces.append(("metacarpal" if index == 0 else "finger_phalanx",
                           _bone_capsule(a, b, .010*length, .009*length, sections=10)))
    center, _, _ = hand_coordinates(np.array([[0., .14, .015]]), wrist, elbow, height, side)
    pieces.insert(0, ("carpals", _ellipsoid(center[0], (.022*length,)*3, 2)))
    return pieces

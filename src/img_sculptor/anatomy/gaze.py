"""Independent gaze controls in the rest frame of the two fitted eyes."""
import numpy as np
from scipy.spatial.transform import Rotation


DIRECTIONS = {"left": (0, 9, 0), "right": (0, -9, 0),
              "up": (-5, 0, 0), "down": (5, 0, 0)}


def gaze_targets(points, normals):
    """Rotate each eye about its own center. Positive X is character left.

    Use the fitted vertex centroid, not the bounding box midpoint, to avoid
    shifting the pivot toward the raised cornea. The eye meshes use the same
    uniformly subdivided topology. Preserve the head joint and neutral pose.
    """
    points = np.asarray(points, float)
    normals = np.asarray(normals, float)
    if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(normals).all()):
        raise ValueError("Invalid eye geometry.")
    for side, sign in (("L", 1), ("R", -1)):
        selected = sign*points[:, 0] > 0
        if selected.sum() < 4 or np.any(points[:, 0] == 0):
            raise ValueError("Expected two separated eyes.")
        local = points[selected]-points[selected].mean(axis=0)
        for label, angles in DIRECTIONS.items():
            rotation = Rotation.from_euler("xyz", angles, degrees=True)
            position = np.zeros_like(points)
            normal = np.zeros_like(normals)
            position[selected] = rotation.apply(local)-local
            normal[selected] = rotation.apply(normals[selected])-normals[selected]
            yield f"gaze_{label}_{side}", position, normal

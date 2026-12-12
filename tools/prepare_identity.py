"""Transfer the first 32 ICT Face Model Light modes to a smooth hm08 face chart.

Read local FaceXModel files from USC-ICT/ICT-FaceKit at the documented revision.
No executable code, image data or external model service is required.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter

# SHA-256 over ordered file digests (landmark indices, neutral, 000 through 031).
EXPECTED = "83a32adea8e0f1c1f9e7b82d233d4f88184573fb7f8a8716e43616a06679efaa"


def read_face(data):
    rows = []
    for line in data.splitlines():
        if line.startswith(b"v "):
            rows.append(line.split()[1:4])
            if len(rows) == 9409:
                break
    return np.asarray(rows, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    names = ["vertex_indices.json", "generic_neutral_mesh.obj"] + [
        f"identity{i:03d}.obj" for i in range(32)]
    digest = hashlib.sha256()
    for name in names:
        digest.update(hashlib.sha256((args.source/name).read_bytes()).digest())
    if digest.hexdigest() != EXPECTED:
        raise SystemExit("Unexpected ICT model data")
    neutral = read_face((args.source/names[1]).read_bytes())
    lm = json.loads((args.source/names[0]).read_text())["idx_to_landmark_verts"]
    # Paired landmarks from the two topologies. Fit the registration on
    # the neutral mesh only, preserving variations of each identity mode.
    anchors = {8: (0., 6.19), 27: (0., 7.31), 30: (0., 6.925),
               33: (0., 6.79), 51: (0., 6.70), 57: (0., 6.535),
               62: (0., 6.625), 16: (.731, 7.31), 14: (.69, 6.91),
               12: (.54, 6.53), 10: (.29, 6.296), 25: (.49, 7.51),
               22: (.13, 7.51), 42: (.19, 7.27), 45: (.44, 7.30),
               35: (.13, 6.85), 54: (.206, 6.62)}
    source, dest = [], []
    for k, xy in anchors.items():
        for sign in ([1, -1] if xy[0] else [1]):
            source.append(neutral[lm[k], :2]*[sign, 1])
            dest.append(np.array(xy)*[sign, 1])
    projected = RBFInterpolator(np.asarray(source), np.asarray(dest),
                                smoothing=.18)(neutral[:, :2])
    valid = (neutral[:, 2] > 4.) & (np.abs(neutral[:, 0]) < 7.5)
    # Reflect the left half to suppress scan noise and avoid inferring
    # asymmetries from sparse, symmetric reference cues.
    query = np.stack(np.meshgrid(np.linspace(0, .8, 33), np.linspace(6., 8., 81)), -1)
    dist, idx = cKDTree(np.abs(projected[valid])).query(query, k=16)
    weights = np.exp(-.5*(dist/.033)**2)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-12)
    modes = []
    for name in names[2:]:
        delta = (read_face((args.source/name).read_bytes())-neutral)[valid]
        delta[:, 0] *= np.sign(neutral[valid, 0])
        field = np.einsum('ijk,ijkc->ijc', weights, delta[idx])
        field = gaussian_filter(field, (1.3, 1.3, 0))
        field[..., 0] *= np.minimum(query[..., 0]/.065, 1)
        # ICT coordinates are about 10 times the native chart scale.
        modes.append(field*.1)
    np.savez_compressed(args.output, modes=np.asarray(modes, dtype="<f4"))


if __name__ == "__main__":
    main()

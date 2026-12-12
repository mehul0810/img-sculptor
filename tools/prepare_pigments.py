"""Extract two additional facial charts from the MakeHuman CC0 system pack."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image

SOURCES = {
    'adult_b': '862a26e335e958b70534cb5f0d7c47ef30ab148a56c42b3e9da969cf76f12963',
    'mature': 'bcb9c2c8ace23880bc4407602a249abbcf4608b6ba0894e423b031913012a363',
}


def extract(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Expected the exact CC0 files listed in resources/anatomy.md')
    # Match the hm08 facial chart used by prepare_head.py.
    row, col = np.indices((576, 700))
    u = .70 + row / 2048
    v = .483 + (col - 349.5) / 2048
    with Image.open(path) as source:
        return np.asarray(source.convert('RGB'))[((1-v)*2048).astype(int), (u*2048).astype(int)]


if __name__ == '__main__':
    maps = {name: extract(Path(path), digest) for (name, digest), path in
            zip(SOURCES.items(), sys.argv[1:], strict=True)}
    np.savez_compressed('src/img_sculptor/resources/pigments.npz', **maps)

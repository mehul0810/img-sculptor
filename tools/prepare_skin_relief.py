"""Create a periodic, normalized face-skin height tile from the CC0 Vitruvian 4K map.

Build dependencies: Python 3.11, numpy, scipy, OpenEXR==3.4.8.
The script reads one local EXR and writes a compact NPZ. It needs no network,
Blender, face identity or reference images.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import OpenEXR
from scipy.ndimage import gaussian_filter

SHA256 = "98ce6827bcb036b5a2d7d40957c40760e49745e3d988331e65fd1a46b1195660"
# Left of the nose, below the eyes in UDIM 1001, excludes other facial parts.
X, Y, SIZE = 1150, 1700, 512
SIGMA = 12.0


def periodic_component(image):
    """Remove the smooth component responsible for opposite-edge jumps."""
    boundary = np.zeros_like(image, dtype=np.float32)
    boundary[0, :] = image[-1, :] - image[0, :]
    boundary[-1, :] = -boundary[0, :]
    boundary[:, 0] += image[:, -1] - image[:, 0]
    boundary[:, -1] -= image[:, -1] - image[:, 0]
    yy = 2*np.pi*np.arange(image.shape[0])[:, None] / image.shape[0]
    xx = 2*np.pi*np.arange(image.shape[1])[None, :] / image.shape[1]
    denom = 2*np.cos(yy)+2*np.cos(xx)-4
    denom[0, 0] = 1
    smooth_ft = np.fft.fft2(boundary)/denom
    smooth_ft[0, 0] = 0
    return image - np.fft.ifft2(smooth_ft).real.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    actual = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if actual != SHA256:
        raise SystemExit(f"Unexpected EXR hash {actual}")
    channels = OpenEXR.File(str(args.source)).channels()
    image = channels["Y"].pixels
    if image.shape != (4096, 4096) or not np.isfinite(image).all():
        raise SystemExit("Expected a finite 4096×4096 grayscale source image")
    crop = np.asarray(image[Y:Y+SIZE, X:X+SIZE], dtype=np.float32)
    # Removing all features broader than ~12 texels leaves surface relief
    # and no recognizable face structure. Do this before quantization.
    high = crop - gaussian_filter(crop, SIGMA)
    high = periodic_component(high)
    high -= high.mean()
    scale = float(np.quantile(np.abs(high), .995))
    if scale <= 0:
        raise SystemExit("Selected patch has no relief variation")
    tile = np.clip(high/scale, -1, 1).astype(np.float16)
    np.savez_compressed(args.output, relief=tile)
    v = tile.astype(np.float32)
    p = np.abs(np.fft.rfft2(v))**2
    fy = np.fft.fftfreq(SIZE)[:, None]
    fx = np.fft.rfftfreq(SIZE)[None, :]
    f = np.sqrt(fx**2+fy**2)
    total = p.sum()
    bands = {name: float(p[(f>=lo)&(f<hi)].sum()/total)
             for name, lo, hi in [('below_1_32',0,1/32),('1_32_to_1_8',1/32,1/8),
                                  ('1_8_to_1_4',1/8,1/4),('above_1_4',1/4,1)]}
    def seam_stats(axis):
        edge = np.take(v, 0, axis=axis)-np.take(v, -1, axis=axis)
        adjacent = np.diff(v, axis=axis)
        return {'seam_rms': float(np.sqrt(np.mean(edge**2))),
                'ordinary_neighbor_rms': float(np.sqrt(np.mean(adjacent**2)))}
    print(json.dumps({'source_sha256': actual, 'source_dtype': str(image.dtype),
                      'crop_xywh':[X,Y,SIZE,SIZE], 'highpass_sigma_pixels':SIGMA,
                      'normalization_abs_p995':scale,
                      'tile_dtype':str(tile.dtype),'min':float(v.min()),'max':float(v.max()),
                      'mean':float(v.mean()),'std':float(v.std()), 'power_fraction':bands,
                      'x_wrap':seam_stats(1), 'y_wrap':seam_stats(0),
                      'output_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()},indent=2))


if __name__ == '__main__':
    main()

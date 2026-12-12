"""Inspect material bindings in the exported GLB without loading external resources."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from img_sculptor.pipeline.glb_skinner import _read_accessor, _read_glb


def inspect_surface_materials(path: Path) -> dict:
    """Check the native atlas contract. This does not assess visual quality or seam correctness."""
    errors = []
    result = {"ok": False, "errors": errors, "embedded_textures": {}, "eye_uv_ranges": {}}
    try:
        doc, binary = _read_glb(path)
        nodes = {node.get("name"): node for node in doc["nodes"] if "mesh" in node}
        skin = doc["meshes"][nodes["skin"]["mesh"]]["primitives"]
        eyes = doc["meshes"][nodes["eyes"]["mesh"]]["primitives"]
        if not skin or not eyes:
            raise ValueError("Skin or eye mesh has no primitives")

        def array(primitive, name):
            a = _read_accessor(doc, binary, primitive["attributes"][name])
            if not len(a) or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name} values")
            return a

        def texture(binding, label):
            if not isinstance(binding, dict):
                raise ValueError(f"Invalid {label} binding")
            if binding.get("texCoord", 0) != 0:
                raise ValueError(f"{label} requires an unsupported UV set")
            image = doc["images"][doc["textures"][binding["index"]]["source"]]
            if "uri" in image or image.get("mimeType") != "image/png":
                raise ValueError(f"{label} must be embedded PNG data")
            view = doc["bufferViews"][image["bufferView"]]
            start, length = view.get("byteOffset", 0), view["byteLength"]
            if view.get("buffer") != 0 or start < 0 or length < 1 or start + length > len(binary):
                raise ValueError(f"Invalid embedded {label} bounds")
            with Image.open(io.BytesIO(binary[start:start + length])) as img:
                if img.format != "PNG" or min(img.size) < 2 or img.width * img.height > 16_777_216:
                    raise ValueError(f"Invalid {label} image")
                if label == "metallic_roughness" and img.mode not in ("RGB", "RGBA"):
                    raise ValueError("Metallic-roughness texture must contain green and blue channels")
                size = list(img.size)
                img.verify()
            result["embedded_textures"][label] = size

        for prim in skin:
            pos, uv, norm, tang = (array(prim, name) for name in
                                   ("POSITION", "TEXCOORD_0", "NORMAL", "TANGENT"))
            if uv.shape != (len(pos), 2) or norm.shape != (len(pos), 3) or tang.shape != (len(pos), 4):
                raise ValueError("Skin attribute dimensions differ")
            if (not np.allclose(np.linalg.norm(norm, axis=1), 1, atol=1e-4)
                    or not np.allclose(np.linalg.norm(tang[:, :3], axis=1), 1, atol=1e-4)
                    or not np.allclose(np.abs(tang[:, 3]), 1, atol=1e-4)):
                raise ValueError("Skin normals or tangent handedness are invalid")
            if np.any(uv < -1e-5) or np.any(uv > 1.00001):
                raise ValueError("Atlas UV coordinates are outside the atlas")
            material = doc["materials"][prim["material"]]
            pbr = material["pbrMetallicRoughness"]
            texture(pbr["baseColorTexture"], "base_color")
            texture(material["normalTexture"], "normal")
            texture(pbr["metallicRoughnessTexture"], "metallic_roughness")

        eye_positions, eye_uvs = [], []
        for prim in eyes:
            pos, uv = array(prim, "POSITION"), array(prim, "TEXCOORD_0")
            if uv.shape != (len(pos), 2):
                raise ValueError("Eye UV dimensions differ")
            texture(doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"], "eyes")
            eye_positions.append(pos)
            eye_uvs.append(uv)
        pos, uv = np.concatenate(eye_positions), np.concatenate(eye_uvs)
        for side, mask in (("left", pos[:, 0] < 0), ("right", pos[:, 0] > 0)):
            if not np.any(mask):
                raise ValueError(f"Missing {side} eye")
            ranges = np.ptp(uv[mask], axis=0)
            result["eye_uv_ranges"][side] = ranges.round(4).tolist()
            if (np.any(ranges < .2) or ranges[0] < .75
                    or np.any(uv[mask].min(axis=0) >= .5) or np.any(uv[mask].max(axis=0) <= .5)
                    or np.any(uv[mask] < -1e-5) or np.any(uv[mask] > 1.00001)):
                raise ValueError(f"Invalid {side} eye UVs")
        result["ok"] = True
    except (ValueError, KeyError, IndexError, TypeError, OSError, EOFError, OverflowError,
            SyntaxError, AttributeError, struct.error, Image.DecompressionBombError) as exc:
        errors.append(str(exc) or type(exc).__name__)
    return result

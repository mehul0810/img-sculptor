"""Genuine glTF 2.0 skinning (JOINTS_0, WEIGHTS_0, skins, inverseBindMatrices, animations)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _quat_from_euler_xyz(rx: float, ry: float, rz: float) -> List[float]:
    """Convert Euler angles (radians) to glTF quaternion [x, y, z, w]."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        round(sx * cy * cz - cx * sy * sz, 6),
        round(cx * sy * cz + sx * cy * sz, 6),
        round(cx * cy * sz - sx * sy * cz, 6),
        round(cx * cy * cz + sx * sy * sz, 6),
    ]


def _read_glb(glb_path: Path) -> Tuple[Dict[str, Any], bytearray]:
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC or version != 2:
        raise ValueError("Invalid GLB v2 file")

    offset = 12
    gltf_json: Dict[str, Any] = {}
    bin_buf = bytearray()
    while offset < len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset: offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_JSON:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_buf = bytearray(chunk_data)
    return gltf_json, bin_buf


def _write_glb(glb_path: Path, gltf_json: Dict[str, Any], bin_buf: bytearray) -> None:
    json_bytes = _pad4(json.dumps(gltf_json, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bytes(bin_buf), b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", GLB_MAGIC, 2, total_len)
    c0 = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    c1 = struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes
    glb_path.write_bytes(header + c0 + c1)


def _append_bin(
    gltf_json: Dict[str, Any],
    bin_buf: bytearray,
    payload: bytes,
    target: int | None = None,
) -> int:
    """Append payload to BIN buffer (4-byte aligned) and return new bufferView index."""
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    byte_offset = len(bin_buf)
    bin_buf.extend(payload)
    bv: Dict[str, Any] = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(payload)}
    if target is not None:
        bv["target"] = target
    gltf_json.setdefault("bufferViews", []).append(bv)
    return len(gltf_json["bufferViews"]) - 1


def _read_accessor_vec3(gltf_json: Dict[str, Any], bin_buf: bytearray, acc_idx: int) -> np.ndarray:
    acc = gltf_json["accessors"][acc_idx]
    bv = gltf_json["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    return np.frombuffer(bin_buf, dtype=np.float32, count=count * 3, offset=offset).reshape(count, 3).copy()


def _compute_skin_weights(vertices: np.ndarray, bones: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smooth 4-bone linear blend skinning JOINTS_0 (uint16) and WEIGHTS_0 (float32)."""
    bone_pos = np.array([b["position"] for b in bones], dtype=np.float32)  # (J, 3)
    # Pairwise distance (N, J)
    diff = vertices[:, None, :] - bone_pos[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1) + 1e-6

    # Pick top-4 nearest bones per vertex
    top4_idx = np.argsort(dist2, axis=1)[:, :4].astype(np.uint16)
    top4_d2 = np.take_along_axis(dist2, top4_idx, axis=1)
    inv_w = 1.0 / (top4_d2 ** 1.5)
    weights = (inv_w / np.sum(inv_w, axis=1, keepdims=True)).astype(np.float32)
    return top4_idx, weights


def attach_skin_and_animation_to_glb(glb_path: Path, rig_data: Dict[str, Any]) -> None:
    """Inject 20-bone skin, JOINTS_0, WEIGHTS_0, inverseBindMatrices, and walk+shoulder animation into GLB."""
    bones = rig_data["bones"]
    gltf_json, bin_buf = _read_glb(glb_path)

    nodes = gltf_json.setdefault("nodes", [])
    # Find skin mesh node
    skin_node_idx = None
    skin_mesh_idx = None
    for idx, n in enumerate(nodes):
        if n.get("name") == "skin" and "mesh" in n:
            skin_node_idx = idx
            skin_mesh_idx = n["mesh"]
            break
    if skin_node_idx is None or skin_mesh_idx is None:
        return

    # 1. Add joint nodes
    bone_name_to_node: Dict[str, int] = {}
    joint_node_indices: List[int] = []
    pos_map = {b["name"]: b["position"] for b in bones}

    for b in bones:
        node_idx = len(nodes)
        bone_name_to_node[b["name"]] = node_idx
        joint_node_indices.append(node_idx)
        parent = b["parent"]
        if parent is None:
            t = b["position"]
        else:
            p_pos = pos_map[parent]
            t = [
                round(b["position"][0] - p_pos[0], 6),
                round(b["position"][1] - p_pos[1], 6),
                round(b["position"][2] - p_pos[2], 6),
            ]
        nodes.append({"name": f"joint_{b['name']}", "translation": t})

    for b in bones:
        if b["parent"] is not None:
            p_idx = bone_name_to_node[b["parent"]]
            c_idx = bone_name_to_node[b["name"]]
            nodes[p_idx].setdefault("children", []).append(c_idx)

    root_joint_idx = bone_name_to_node["root"]
    gltf_json["scenes"][0]["nodes"].append(root_joint_idx)

    # 2. Inverse bind matrices (column-major float32)
    ibm_list = []
    for b in bones:
        x, y, z = b["position"]
        mat = np.eye(4, dtype=np.float32)
        mat[0, 3] = -x
        mat[1, 3] = -y
        mat[2, 3] = -z
        # glTF stores matrices column-major
        ibm_list.append(mat.T.flatten())
    ibm_arr = np.concatenate(ibm_list).astype(np.float32)
    ibm_bv = _append_bin(gltf_json, bin_buf, ibm_arr.tobytes())
    ibm_acc = len(gltf_json["accessors"])
    gltf_json["accessors"].append({
        "bufferView": ibm_bv,
        "componentType": 5126,  # FLOAT
        "count": len(bones),
        "type": "MAT4",
    })

    # 3. Skin weights for skin_mesh primitives
    mesh = gltf_json["meshes"][skin_mesh_idx]
    for prim in mesh["primitives"]:
        pos_acc = prim["attributes"]["POSITION"]
        verts = _read_accessor_vec3(gltf_json, bin_buf, pos_acc)
        joints, weights = _compute_skin_weights(verts, bones)

        j_bv = _append_bin(gltf_json, bin_buf, joints.tobytes(), target=34962)
        j_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({
            "bufferView": j_bv,
            "componentType": 5123,  # UNSIGNED_SHORT
            "count": len(verts),
            "type": "VEC4",
        })

        w_bv = _append_bin(gltf_json, bin_buf, weights.tobytes(), target=34962)
        w_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({
            "bufferView": w_bv,
            "componentType": 5126,  # FLOAT
            "count": len(verts),
            "type": "VEC4",
        })

        prim["attributes"]["JOINTS_0"] = j_acc
        prim["attributes"]["WEIGHTS_0"] = w_acc

    gltf_json["skins"] = [{
        "name": "human_anatomy_rig",
        "inverseBindMatrices": ibm_acc,
        "skeleton": root_joint_idx,
        "joints": joint_node_indices,
    }]
    nodes[skin_node_idx]["skin"] = 0

    # 4. Add walk + shoulder-bend verification animation clip
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
    t_bv = _append_bin(gltf_json, bin_buf, times.tobytes())
    t_acc = len(gltf_json["accessors"])
    gltf_json["accessors"].append({
        "bufferView": t_bv,
        "componentType": 5126,
        "count": 5,
        "type": "SCALAR",
        "min": [0.0],
        "max": [2.0],
    })

    anim_specs = {
        "hip_L": [0.0, 0.38, 0.0, -0.32, 0.0],
        "hip_R": [0.0, -0.32, 0.0, 0.38, 0.0],
        "knee_L": [0.0, 0.15, 0.55, 0.10, 0.0],
        "knee_R": [0.0, 0.55, 0.10, 0.15, 0.0],
        "shoulder_L": [0.0, -0.25, 0.0, 0.30, 0.0],
        "shoulder_R": [0.0, 0.30, 0.0, -0.25, 0.0],
    }

    samplers = []
    channels = []
    for b_name, angles in anim_specs.items():
        if b_name not in bone_name_to_node:
            continue
        quats = np.array([_quat_from_euler_xyz(a, 0.0, 0.0) for a in angles], dtype=np.float32)
        q_bv = _append_bin(gltf_json, bin_buf, quats.tobytes())
        q_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({
            "bufferView": q_bv,
            "componentType": 5126,
            "count": 5,
            "type": "VEC4",
        })
        samp_idx = len(samplers)
        samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
        channels.append({
            "sampler": samp_idx,
            "target": {"node": bone_name_to_node[b_name], "path": "rotation"},
        })

    gltf_json["animations"] = [{
        "name": "walk_and_shoulder_bend",
        "channels": channels,
        "samplers": samplers,
    }]

    gltf_json["buffers"][0]["byteLength"] = len(bin_buf)
    _write_glb(glb_path, gltf_json, bin_buf)


def verify_skinned_glb(glb_path: Path) -> Dict[str, Any]:
    """Parse GLB and verify genuine skinning, weights, joints, and animation clip."""
    gltf_json, _ = _read_glb(glb_path)
    skins = gltf_json.get("skins", [])
    animations = gltf_json.get("animations", [])
    has_joints_attr = False
    has_weights_attr = False
    for mesh in gltf_json.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "JOINTS_0" in attrs:
                has_joints_attr = True
            if "WEIGHTS_0" in attrs:
                has_weights_attr = True

    return {
        "skin_count": len(skins),
        "joint_count": len(skins[0].get("joints", [])) if skins else 0,
        "has_joints_0": has_joints_attr,
        "has_weights_0": has_weights_attr,
        "animation_count": len(animations),
        "animation_names": [a.get("name") for a in animations],
    }

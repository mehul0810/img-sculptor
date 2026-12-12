"""Genuine glTF 2.0 bone-segment skinning, FACS morph targets, animation, and LBS verification."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_TORSO_HEAD_BONES = {"root", "pelvis", "spine_lumbar", "spine_thoracic", "neck", "head", "clavicle_L", "clavicle_R"}
_ARM_L_BONES = {"clavicle_L", "shoulder_L", "elbow_L", "wrist_L"}
_ARM_R_BONES = {"clavicle_R", "shoulder_R", "elbow_R", "wrist_R"}
_LEG_L_BONES = {"pelvis", "hip_L", "knee_L", "ankle_L"}
_LEG_R_BONES = {"pelvis", "hip_R", "knee_R", "ankle_R"}


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _quat_from_euler_xyz(rx: float, ry: float, rz: float) -> List[float]:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        round(sx * cy * cz - cx * sy * sz, 6),
        round(cx * sy * cz + sx * cy * sz, 6),
        round(cx * cy * sz - sx * sy * cz, 6),
        round(cx * cy * cz + sx * sy * sz, 6),
    ]


def _quat_to_mat4(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1.0 - 2.0 * (yy + zz)
    m[0, 1] = 2.0 * (xy - wz)
    m[0, 2] = 2.0 * (xz + wy)
    m[1, 0] = 2.0 * (xy + wz)
    m[1, 1] = 1.0 - 2.0 * (xx + zz)
    m[1, 2] = 2.0 * (yz - wx)
    m[2, 0] = 2.0 * (xz - wy)
    m[2, 1] = 2.0 * (yz + wx)
    m[2, 2] = 1.0 - 2.0 * (xx + yy)
    m[0, 3] = float(t[0])
    m[1, 3] = float(t[1])
    m[2, 3] = float(t[2])
    return m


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
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    byte_offset = len(bin_buf)
    bin_buf.extend(payload)
    bv: Dict[str, Any] = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(payload)}
    if target is not None:
        bv["target"] = target
    gltf_json.setdefault("bufferViews", []).append(bv)
    return len(gltf_json["bufferViews"]) - 1


def _read_accessor(gltf_json: Dict[str, Any], bin_buf: bytearray, acc_idx: int) -> np.ndarray:
    acc = gltf_json["accessors"][acc_idx]
    bv = gltf_json["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[ctype]
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    arr = np.frombuffer(bin_buf, dtype=dtype, count=count * comps, offset=offset).copy()
    return arr if comps == 1 else arr.reshape(count, comps)


def _point_to_segment_dist2(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distance from points (N, 3) to line segment a -> b."""
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if len2 < 1e-8:
        d = pts - a[None, :]
        return np.sum(d * d, axis=1)
    t = np.clip(np.dot(pts - a[None, :], ab) / len2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    d = pts - proj
    return np.sum(d * d, axis=1)


def _compute_vertex_tangents(
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Compute MikkTSpace-style per-vertex VEC4 tangents [tx, ty, tz, w] for glTF 2.0."""
    tan1 = np.zeros_like(verts, dtype=np.float32)
    tan2 = np.zeros_like(verts, dtype=np.float32)

    tris = indices.reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    uv0 = uvs[tris[:, 0]]
    uv1 = uvs[tris[:, 1]]
    uv2 = uvs[tris[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    denom = du1 * dv2 - du2 * dv1
    safe = np.abs(denom) > 1e-8
    inv_d = np.where(safe, 1.0 / np.where(safe, denom, 1.0), 0.0)

    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_d[:, None]
    tdir = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_d[:, None]

    np.add.at(tan1, tris[:, 0], sdir)
    np.add.at(tan1, tris[:, 1], sdir)
    np.add.at(tan1, tris[:, 2], sdir)
    np.add.at(tan2, tris[:, 0], tdir)
    np.add.at(tan2, tris[:, 1], tdir)
    np.add.at(tan2, tris[:, 2], tdir)

    # Gram-Schmidt orthogonalize against vertex normal
    n = normals
    dot_nt = np.sum(n * tan1, axis=1, keepdims=True)
    t_ortho = tan1 - n * dot_nt
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)

    # Fallback tangent where UV derivative is degenerate
    fallback = np.cross(n, np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback2 = np.cross(n, np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    fb_unit = np.where(fb_len > 1e-5, fallback / np.maximum(fb_len, 1e-6), fallback2 / np.maximum(np.linalg.norm(fallback2, axis=1, keepdims=True), 1e-6))

    t_unit = np.where(t_len > 1e-6, t_ortho / np.maximum(t_len, 1e-6), fb_unit)
    handedness = np.where(np.sum(np.cross(n, t_unit) * tan2, axis=1, keepdims=True) < 0.0, -1.0, 1.0).astype(np.float32)
    return np.concatenate([t_unit.astype(np.float32), handedness], axis=1)


def _compute_segment_skin_weights(
    vertices: np.ndarray,
    bones: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute anatomically partitioned bone-segment LBS weights (JOINTS_0, WEIGHTS_0)."""
    name_to_idx = {b["name"]: i for i, b in enumerate(bones)}
    pos_map = {b["name"]: np.array(b["position"], dtype=np.float32) for b in bones}

    y_hip = float(pos_map["hip_L"][1])
    sh_x_l = float(pos_map["shoulder_L"][0])
    sh_x_r = float(pos_map["shoulder_R"][0])
    y_sh = float(pos_map["shoulder_L"][1])

    # Precompute segment squared distances for each bone (parent -> bone)
    n_verts = len(vertices)
    n_bones = len(bones)
    seg_d2 = np.full((n_verts, n_bones), 1e9, dtype=np.float32)

    for j_idx, b in enumerate(bones):
        p_name = b["parent"]
        a = pos_map[p_name] if p_name else pos_map[b["name"]]
        b_pt = pos_map[b["name"]]
        seg_d2[:, j_idx] = _point_to_segment_dist2(vertices, a, b_pt) + 1e-6

    # Enforce anatomical region masks so limbs never cross-bind
    allowed = np.zeros((n_verts, n_bones), dtype=bool)
    for i, (vx, vy, _) in enumerate(vertices):
        if vy < y_hip - 0.015:
            allowed_names = _LEG_L_BONES if vx >= 0.0 else _LEG_R_BONES
        elif vx > sh_x_l * 0.88 and vy <= y_sh + 0.05:
            allowed_names = _ARM_L_BONES
        elif vx < sh_x_r * 0.88 and vy <= y_sh + 0.05:
            allowed_names = _ARM_R_BONES
        else:
            allowed_names = _TORSO_HEAD_BONES

        for bn in allowed_names:
            if bn in name_to_idx:
                allowed[i, name_to_idx[bn]] = True

    masked_d2 = np.where(allowed, seg_d2, 1e9)
    top4_idx = np.argsort(masked_d2, axis=1)[:, :4].astype(np.uint16)
    top4_d2 = np.take_along_axis(masked_d2, top4_idx, axis=1)
    inv_w = np.where(top4_d2 < 1e8, 1.0 / (top4_d2 ** 1.6), 0.0)
    w_sum = np.sum(inv_w, axis=1, keepdims=True)
    # Safety fallback if any row had zero allowed weight
    inv_w = np.where(w_sum > 1e-8, inv_w, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    weights = (inv_w / np.sum(inv_w, axis=1, keepdims=True)).astype(np.float32)
    return top4_idx, weights


def _compute_region_skin_weights(
    vertices: np.ndarray,
    bones: List[Dict[str, Any]],
    bindings: list,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bind known surface regions without classifying a hand by its height.

    Each binding identifies a contiguous portion of the exported POSITION
    accessor. The input is generated alongside the mesh, so an incomplete or
    invalid table is an error rather than a reason to silently change binding.
    """
    regions = {"arm_L", "arm_R", "leg_L", "leg_R", "torso", "head", "pelvis"}
    names = {bone["name"]: index for index, bone in enumerate(bones)}
    positions = {bone["name"]: np.asarray(bone["position"], dtype=np.float64) for bone in bones}
    joints = np.zeros((len(vertices), 4), dtype=np.uint16)
    weights = np.zeros((len(vertices), 4), dtype=np.float32)
    start = 0
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("Surface bindings must cover every skin vertex.")
    for item in bindings:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Invalid surface binding entry.")
        end, region = item
        if type(end) is not int or not start < end <= len(vertices) or not isinstance(region, str) or region not in regions:
            raise ValueError("Invalid surface binding range or region.")
        points = np.asarray(vertices[start:end], dtype=np.float64)
        if region == "head":
            joints[start:end, 0] = names["head"]
            weights[start:end, 0] = 1
        elif region.startswith(("arm_", "leg_")):
            side = region[-1]
            if region.startswith("arm_"):
                chain = [f"shoulder_{side}", f"elbow_{side}", f"wrist_{side}"]
                anchor = f"clavicle_{side}"
            else:
                chain = [f"hip_{side}", f"knee_{side}", f"ankle_{side}"]
                anchor = "pelvis"
            # The first projection anchors the shoulder, the second fades
            # into the wrist or ankle. Both are measured in the rest pose.
            projected = []
            for a, b in zip(chain[:-1], chain[1:]):
                first, last = positions[a], positions[b]
                segment = last - first
                length2 = float(np.dot(segment, segment))
                if length2 < 1e-12:
                    raise ValueError("A limb segment has coincident joints.")
                t = np.clip((points - first) @ segment / length2, 0, 1)
                projected.append(t)
            if region.startswith("leg_"):
                # Fade out the pelvic attachment down the upper thigh. This
                # keeps the shared crotch ring attached in the walk cycle.
                thigh = positions[chain[0]][1] - positions[chain[1]][1]
                alpha = np.clip((positions[chain[0]][1]-points[:, 1]) / max(thigh, 1e-6), 0, 1)
                anchor_weight = np.clip((.57-alpha)/.36, 0, 1)
                anchor_weight = anchor_weight**2*(3-2*anchor_weight)
            else:
                anchor_weight = .3 * np.clip(1 - projected[0] / .2, 0, 1)
            # Center the hinge blend on the elbow or knee. Applying the full
            # distal rotation above the hinge creates a ledge in a bent limb.
            axis = positions[chain[2]]-positions[chain[0]]
            distance = (points-positions[chain[1]]) @ axis / max(axis@axis, 1e-12)
            hinge = distance < .15
            primary = np.where(hinge, names[chain[0]], names[chain[1]])
            secondary = np.where(hinge, names[chain[1]], names[chain[2]])
            t = np.where(hinge, .5+distance/.27, (projected[1]-.72)/.28)
            t = np.clip(t, 0, 1)
            t = t*t*(3-2*t)
            joints[start:end, 0] = primary
            joints[start:end, 1] = secondary
            joints[start:end, 2] = names[anchor]
            weights[start:end, 0] = (1 - t) * (1 - anchor_weight)
            weights[start:end, 1] = t * (1 - anchor_weight)
            weights[start:end, 2] = anchor_weight
        else:
            allowed = (["pelvis", "spine_lumbar"] if region == "pelvis" else
                       ["pelvis", "spine_lumbar", "spine_thoracic", "neck", "clavicle_L", "clavicle_R"])
            dist = []
            for name in allowed:
                bone = bones[names[name]]
                first = positions[bone["parent"]] if bone["parent"] else positions[name]
                dist.append(_point_to_segment_dist2(points, first, positions[name]) + 1e-6)
            distances = np.stack(dist, axis=1)
            choice = np.argsort(distances, axis=1)[:, :4]
            chosen = np.take_along_axis(distances, choice, axis=1)
            count = choice.shape[1]
            joints[start:end, :count] = np.asarray([names[name] for name in allowed])[choice]
            inv = 1.0 / chosen ** 1.6
            weights[start:end, :count] = inv / np.sum(inv, axis=1, keepdims=True)
        start = end
    if start != len(vertices):
        raise ValueError("Surface bindings must cover every skin vertex.")
    # glTF requires unused joint slots to be zero.
    joints[weights == 0] = 0
    return joints, weights


def _hm08_expression_deltas(vertices: np.ndarray, rig_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Produce local template-space expression offsets for the modeled head.

    The ordered face vertices match the shipped MakeHuman-derived template.
    Coordinates are sampled before facial fitting, so the selection follows
    the same features when the face is resized or fitted to a reference.
    These are simple expression controls, not a validated FACS rig.
    """
    from img_sculptor.anatomy.head import _template, lash_paths, oral_surface

    topology = rig_data["head_topology"]
    key = {"hm08_base": "base", "hm08_smooth": "smooth"}.get(topology)
    if key is None:
        raise ValueError("Unsupported head topology")
    start = 0
    first = last = None
    for end, region in rig_data.get("surface_bindings", []):
        if region == "head":
            first, last = start, end
            break
        start = end
    source = _template()[key][:, :3].astype(np.float64)
    count = len(source)
    lashes = lash_paths() if key == "smooth" else None
    lash_count = len(lashes)*lashes.shape[1]*4 if lashes is not None else 0
    lining = np.asarray(oral_surface().vertices)
    if first is None or first + count + lash_count + len(lining) > last or last > len(vertices):
        raise ValueError("Head binding does not contain the expected topology")
    # Estimate axis scales from the mapped vertices. Existing image fitting
    # applies a smooth local warp, so global least squares is a conservative
    # size estimate and preserves the established direction in each axis.
    mapped = np.asarray(vertices[first:first+count], dtype=np.float64)
    centered = source - source.mean(axis=0)
    denominator = np.sum(centered*centered, axis=0)
    scale = np.sum(centered*(mapped-mapped.mean(axis=0)), axis=0) / denominator
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Invalid fitted head scale")

    def compute(points):
        x, y, z = points.T
        ax = np.abs(x)
        front = np.clip((z-1.08)/.22, 0, 1)
        # The lid margins meet over the cornea. Narrow the sweep toward
        # both corners so the lower row cannot ride above the upper lashes.
        eye = np.exp(-np.abs((ax-.326)/.143)**2.8) * front
        upper = np.exp(-((y-7.327)/.062)**2)
        lower = np.exp(-((y-7.238)/.048)**2)
        blink = np.zeros_like(points)
        blink[:, 1] = eye*(-.082*upper+.024*lower)
        blink[:, 2] = eye*(.015*upper+.006*lower)
        mouth = np.exp(-((ax/.36)**4))*np.exp(-((y-6.61)/.31)**4)*front
        jaw = np.zeros_like(points)
        jaw[:, 1] = -.035 * mouth * np.clip((6.64-y)/.13, 0, 1)
        jaw[:, 2] = -.008 * mouth * np.clip((6.64-y)/.13, 0, 1)
        # A smile draws the mouth corners out and up, bunches the cheeks,
        # and lifts the lower eyelid. The lining follows the same warp.
        corner = np.exp(-((ax-.264)/.164)**2 - ((y-6.635)/.136)**2)*front
        cheek = np.exp(-((ax-.37)/.15)**2 - ((y-6.91)/.22)**2)*front
        lower_eye = np.exp(-np.abs((ax-.32)/.15)**4 - ((y-7.245)/.06)**2)*front
        upper_eye = np.exp(-np.abs((ax-.32)/.15)**4 - ((y-7.328)/.065)**2)*front
        outer_brow = np.exp(-((ax-.405)/.14)**2 - ((y-7.46)/.10)**2)*front
        smile = np.zeros_like(points)
        smile[:, 1] = .048*corner + .021*cheek + .008*lower_eye + .002*upper_eye + .004*outer_brow
        smile[:, 0] = np.tanh(x/.065)*(.027*corner + .004*cheek)
        smile[:, 2] = .004*cheek + .002*lower_eye
        brow_weight = np.exp(-((ax-.30)/.18)**4 - ((y-7.45)/.075)**2)*front
        brow = np.zeros_like(points)
        brow[:, 1] = -.038*brow_weight
        brow[:, 0] = -np.sign(x)*.025*brow_weight
        return {"blink": blink, "jaw_open": jaw, "smile": smile, "brow_furrow": brow}

    local = compute(source)
    if lash_count:
        # Attach every ring of a strand to its root. Sampling the eyelid
        # deformation at each tip independently stretches lashes on closure.
        roots = lashes[:, :1, :]
        lash = {name: np.broadcast_to(delta[:, None, :], lashes.shape).copy()
                for name, delta in compute(roots[:, 0, :]).items()}
        # The upper lashes sweep down over the eye as its lid closes.
        upper = roots[:, :, 1] > 7.285
        angle = np.where(upper, .86, .10)
        dy, dz = np.moveaxis((lashes-roots)[:, :, 1:], -1, 0)
        lash["blink"][:, :, 1] += (np.cos(angle)-1)*dy - np.sin(angle)*dz
        lash["blink"][:, :, 2] += np.sin(angle)*dy + (np.cos(angle)-1)*dz
    mouth_start = first + count + lash_count
    oral_motion = compute(lining)
    result = {}
    for name, delta in local.items():
        data = np.zeros_like(vertices, dtype=np.float32)
        data[first:first+count] = delta * scale
        if name in ("smile", "jaw_open"):
            data[mouth_start:mouth_start+len(lining)] = oral_motion[name] * scale
        if lash_count:
            data[first+count:first+count+lash_count] = np.repeat(lash[name].reshape(-1, 3), 4, axis=0) * scale
        result[name] = data
    return result


def _build_facs_morph_deltas(vertices: np.ndarray, rig_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Generate approximate expression POSITION deltas for the chosen head."""
    if rig_data.get("head_topology"):
        return _hm08_expression_deltas(vertices, rig_data)
    pos_map = {b["name"]: np.array(b["position"], dtype=np.float32) for b in rig_data["bones"]}
    y_eye = float(pos_map["head"][1])
    y_neck = float(pos_map["neck"][1])
    head_h = max(0.18, (y_eye - y_neck) * 2.1)
    y_mouth = y_eye - 0.30 * head_h
    y_brow = y_eye + 0.14 * head_h

    deltas: Dict[str, np.ndarray] = {}

    # 1. blink: upper orbital/eyelid region closes slightly downward
    d_blink = np.zeros_like(vertices, dtype=np.float32)
    eye_mask = (np.abs(vertices[:, 1] - y_eye) < 0.025) & (vertices[:, 2] > 0.03) & (np.abs(vertices[:, 0]) > 0.015) & (np.abs(vertices[:, 0]) < 0.065)
    d_blink[eye_mask, 1] = -0.008
    deltas["blink"] = d_blink

    # 2. jaw_open: lower jaw/chin drops along -Y and slightly -Z
    d_jaw = np.zeros_like(vertices, dtype=np.float32)
    jaw_mask = (vertices[:, 1] < y_mouth) & (vertices[:, 1] > y_neck + 0.03) & (vertices[:, 2] > 0.0)
    falloff = np.clip((y_mouth - vertices[jaw_mask, 1]) / (0.35 * head_h), 0.0, 1.0)
    d_jaw[jaw_mask, 1] = -0.018 * falloff
    d_jaw[jaw_mask, 2] = -0.006 * falloff
    deltas["jaw_open"] = d_jaw

    # 3. smile: lip corners lift upward and outward
    d_smile = np.zeros_like(vertices, dtype=np.float32)
    corner_mask = (np.abs(vertices[:, 1] - y_mouth) < 0.025) & (vertices[:, 2] > 0.03) & (np.abs(vertices[:, 0]) > 0.015) & (np.abs(vertices[:, 0]) < 0.055)
    d_smile[corner_mask, 1] = 0.008
    d_smile[corner_mask, 0] = np.sign(vertices[corner_mask, 0]) * 0.006
    deltas["smile"] = d_smile

    # 4. brow_furrow: brow draws inward & downward
    d_brow = np.zeros_like(vertices, dtype=np.float32)
    brow_mask = (np.abs(vertices[:, 1] - y_brow) < 0.022) & (vertices[:, 2] > 0.03) & (np.abs(vertices[:, 0]) < 0.055)
    d_brow[brow_mask, 1] = -0.006
    d_brow[brow_mask, 0] = -np.sign(vertices[brow_mask, 0]) * 0.004
    deltas["brow_furrow"] = d_brow

    return deltas


def _bind_face_material(doc, binary, mesh, triangle_mask, maps):
    """Split only the indices. Both draws share the ordered rig and morph targets."""
    (body,) = mesh["primitives"]
    idx = body["indices"]
    indices = _read_accessor(doc, binary, idx).reshape(-1, 3)
    if triangle_mask.shape != (len(indices),) or triangle_mask.all() or not triangle_mask.any():
        raise ValueError("Invalid face triangle selection.")
    accessor = doc["accessors"][idx]
    view = doc["bufferViews"][accessor["bufferView"]]
    if view.get("byteStride") or accessor.get("byteOffset") or view["byteLength"] != indices.nbytes:
        raise ValueError("Expected a tightly packed, dedicated index buffer.")
    offset = view.get("byteOffset", 0)
    rest, head = indices[~triangle_mask], indices[triangle_mask]
    binary[offset:offset+indices.nbytes] = rest.tobytes() + head.tobytes()
    accessor.update(count=rest.size, min=[int(rest.min())], max=[int(rest.max())])
    head_index = len(doc["accessors"])
    doc["accessors"].append(dict(accessor, byteOffset=rest.nbytes, count=head.size,
                                 min=[int(head.min())], max=[int(head.max())]))

    def embed(name):
        image_index = len(doc["images"])
        data = maps[name].read_bytes()
        doc["images"].append({"name": "face_" + name, "mimeType": "image/png",
                              "bufferView": _append_bin(doc, binary, data)})
        doc["textures"].append({"source": image_index})
        return {"index": len(doc["textures"]) - 1}

    face_index = len(doc["materials"])
    doc["materials"].append({
        "name": "facial_skin",
        "pbrMetallicRoughness": {"baseColorTexture": embed("albedo"), "metallicFactor": 0.,
                                 "roughnessFactor": 1., "metallicRoughnessTexture": embed("metallic_roughness")},
        "normalTexture": embed("normal"),
    })
    mesh["primitives"].append(dict(body, indices=head_index, material=face_index))
    mesh.setdefault("extras", {})["face_resolution"] = maps["resolution"]


def _anatomy_attributes(doc, buf, rig, layer, primitive):
    """Bind named components by their generated ranges, never nearest joint."""
    count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
    ids = {b["name"]: i for i, b in enumerate(rig["bones"])}
    joints = np.zeros((count, 4), dtype="<u2")
    weights = np.zeros((count, 4), dtype="<f4")
    weights[:, 0] = 1.
    start = 0
    for stop, joint, _ in rig["anatomy_bindings"][layer]:
        if not start < stop <= count or joint not in ids:
            raise ValueError("Invalid anatomy binding.")
        joints[start:stop, 0] = ids[joint]
        start = stop
    if start != count:
        raise ValueError("Incomplete anatomy layer.")
    for name, data, component in (("JOINTS_0", joints, 5123), ("WEIGHTS_0", weights, 5126)):
        view = _append_bin(doc, buf, data.tobytes(), target=34962)
        primitive["attributes"][name] = len(doc["accessors"])
        doc["accessors"].append({"bufferView": view, "componentType": component,
                                 "count": count, "type": "VEC4"})


def attach_skin_and_animation_to_glb(glb_path: Path, rig_data: Dict[str, Any], *,
                                     face_triangles=None, face_maps=None) -> None:
    """Inject bone-segment skinning, FACS morph targets, and walk+shoulder-bend animation into GLB."""
    bones = rig_data["bones"]
    gltf_json, bin_buf = _read_glb(glb_path)

    from img_sculptor.anatomy import face_identity
    if rig_data.get("face_shape_model") == face_identity.MODEL:
        gltf_json["asset"]["copyright"] = face_identity.license_text()
    if rig_data.get("atlas_anatomy"):
        from img_sculptor.anatomy.atlas_bones import credits
        asset = gltf_json["asset"]
        asset["copyright"] = (asset.get("copyright", "")+"\n"+credits()).strip()
    nodes = gltf_json.setdefault("nodes", [])
    skin_node_idx = None
    skin_mesh_idx = None
    eyes_node_idx = None
    eyes_mesh_idx = None
    for idx, n in enumerate(nodes):
        if n.get("name") == "skin" and "mesh" in n:
            skin_node_idx = idx
            skin_mesh_idx = n["mesh"]
        elif n.get("name") == "eyes" and "mesh" in n:
            eyes_node_idx = idx
            eyes_mesh_idx = n["mesh"]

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

    # 2. Inverse bind matrices
    ibm_list = []
    for b in bones:
        x, y, z = b["position"]
        mat = np.eye(4, dtype=np.float32)
        mat[0, 3] = -x
        mat[1, 3] = -y
        mat[2, 3] = -z
        ibm_list.append(mat.T.flatten())
    ibm_arr = np.concatenate(ibm_list).astype(np.float32)
    ibm_bv = _append_bin(gltf_json, bin_buf, ibm_arr.tobytes())
    ibm_acc = len(gltf_json["accessors"])
    gltf_json["accessors"].append({
        "bufferView": ibm_bv,
        "componentType": 5126,
        "count": len(bones),
        "type": "MAT4",
    })

    # 3. Skin weights + FACS morph targets on skin_mesh
    mesh = gltf_json["meshes"][skin_mesh_idx]
    bindings = rig_data.get("surface_bindings")
    if bindings is not None and len(mesh["primitives"]) != 1:
        raise ValueError("Surface bindings require one ordered skin primitive.")
    morph_names: List[str] = []
    for prim in mesh["primitives"]:
        pos_acc = prim["attributes"]["POSITION"]
        verts = _read_accessor(gltf_json, bin_buf, pos_acc)
        joints, weights = (_compute_region_skin_weights(verts, bones, bindings)
                           if bindings is not None else _compute_segment_skin_weights(verts, bones))

        j_bv = _append_bin(gltf_json, bin_buf, joints.tobytes(), target=34962)
        j_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({
            "bufferView": j_bv,
            "componentType": 5123,
            "count": len(verts),
            "type": "VEC4",
        })

        w_bv = _append_bin(gltf_json, bin_buf, weights.tobytes(), target=34962)
        w_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({
            "bufferView": w_bv,
            "componentType": 5126,
            "count": len(verts),
            "type": "VEC4",
        })

        prim["attributes"]["JOINTS_0"] = j_acc
        prim["attributes"]["WEIGHTS_0"] = w_acc

        # Explicit TANGENT (VEC4) when NORMAL, TEXCOORD_0, and indices exist (eliminates generated-tangent warnings)
        if "NORMAL" in prim["attributes"] and "TEXCOORD_0" in prim["attributes"] and "indices" in prim and "TANGENT" not in prim["attributes"]:
            norms = _read_accessor(gltf_json, bin_buf, prim["attributes"]["NORMAL"])
            uvs = _read_accessor(gltf_json, bin_buf, prim["attributes"]["TEXCOORD_0"])
            idxs = _read_accessor(gltf_json, bin_buf, prim["indices"])
            tangents = _compute_vertex_tangents(verts, norms, uvs, idxs)
            tan_bv = _append_bin(gltf_json, bin_buf, tangents.tobytes(), target=34962)
            tan_acc = len(gltf_json["accessors"])
            gltf_json["accessors"].append({
                "bufferView": tan_bv,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC4",
            })
            prim["attributes"]["TANGENT"] = tan_acc

        # FACS morph targets
        deltas = _build_facs_morph_deltas(verts, rig_data)
        targets = []
        morph_names = list(deltas.keys())
        for m_name in morph_names:
            d_arr = deltas[m_name].astype(np.float32)
            d_bv = _append_bin(gltf_json, bin_buf, d_arr.tobytes(), target=34962)
            d_acc = len(gltf_json["accessors"])
            gltf_json["accessors"].append({
                "bufferView": d_bv,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": d_arr.min(axis=0).tolist(),
                "max": d_arr.max(axis=0).tolist(),
            })
            targets.append({"POSITION": d_acc})
        prim["targets"] = targets

    if morph_names:
        mesh["weights"] = [0.0] * len(morph_names)
        mesh.setdefault("extras", {})["targetNames"] = morph_names
    if face_triangles is not None:
        _bind_face_material(gltf_json, bin_buf, mesh, face_triangles, face_maps)

    # Bind eyes rigidly to head bone
    head_bone_idx = next(i for i, b in enumerate(bones) if b["name"] == "head")
    if eyes_node_idx is not None and eyes_mesh_idx is not None:
        eye_mesh = gltf_json["meshes"][eyes_mesh_idx]
        for prim in eye_mesh["primitives"]:
            e_verts = _read_accessor(gltf_json, bin_buf, prim["attributes"]["POSITION"])
            ej = np.zeros((len(e_verts), 4), dtype=np.uint16)
            ej[:, 0] = head_bone_idx
            ew = np.zeros((len(e_verts), 4), dtype=np.float32)
            ew[:, 0] = 1.0
            ej_bv = _append_bin(gltf_json, bin_buf, ej.tobytes(), target=34962)
            ej_acc = len(gltf_json["accessors"])
            gltf_json["accessors"].append({"bufferView": ej_bv, "componentType": 5123, "count": len(e_verts), "type": "VEC4"})
            ew_bv = _append_bin(gltf_json, bin_buf, ew.tobytes(), target=34962)
            ew_acc = len(gltf_json["accessors"])
            gltf_json["accessors"].append({"bufferView": ew_bv, "componentType": 5126, "count": len(e_verts), "type": "VEC4"})
            prim["attributes"]["JOINTS_0"] = ej_acc
            prim["attributes"]["WEIGHTS_0"] = ew_acc
            if rig_data.get("head_topology") == "hm08_smooth":
                from img_sculptor.anatomy.gaze import gaze_targets
                normals = _read_accessor(gltf_json, bin_buf, prim["attributes"]["NORMAL"])
                names = []
                prim["targets"] = []
                for name, position, normal in gaze_targets(e_verts, normals):
                    names.append(name)
                    target = {}
                    for attr, delta in (("POSITION", position), ("NORMAL", normal)):
                        values = delta.astype("<f4")
                        view = _append_bin(gltf_json, bin_buf, values.tobytes(), target=34962)
                        target[attr] = len(gltf_json["accessors"])
                        gltf_json["accessors"].append({
                            "bufferView": view, "componentType": 5126, "count": len(values),
                            "type": "VEC3", "min": values.min(axis=0).tolist(),
                            "max": values.max(axis=0).tolist(),
                        })
                    prim["targets"].append(target)
                eye_mesh.setdefault("extras", {})["targetNames"] = names
                eye_mesh["weights"] = [0.] * len(names)
        nodes[eyes_node_idx]["skin"] = 0

    gltf_json["skins"] = [{
        "name": "human_anatomy_rig",
        "inverseBindMatrices": ibm_acc,
        "skeleton": root_joint_idx,
        "joints": joint_node_indices,
    }]
    nodes[skin_node_idx]["skin"] = 0

    # Promote skinned mesh nodes to scene root per glTF 2.0 spec (avoids NODE_SKINNED_MESH_NON_ROOT)
    skinned_indices = [i for i in (skin_node_idx, eyes_node_idx) if i is not None]
    for layer in rig_data.get("anatomy_bindings", {}):
        i = next(i for i, node in enumerate(nodes) if node.get("name") == layer and "mesh" in node)
        anatomy = gltf_json["meshes"][nodes[i]["mesh"]]
        primitive, = anatomy["primitives"]
        _anatomy_attributes(gltf_json, bin_buf, rig_data, layer, primitive)
        nodes[i]["skin"] = 0
        skinned_indices.append(i)
    for n in nodes:
        if "children" in n:
            n["children"] = [c for c in n["children"] if c not in skinned_indices]
    scene_nodes = gltf_json["scenes"][0].setdefault("nodes", [])
    for si in skinned_indices:
        if si not in scene_nodes:
            scene_nodes.append(si)

    # 4. Walk + shoulder-bend verification animation clip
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
        "shoulder_L": [0.0, -0.28, 0.0, 0.34, 0.0],
        "shoulder_R": [0.0, 0.34, 0.0, -0.28, 0.0],
    }

    samplers = []
    channels = []
    for b_name, angles in anim_specs.items():
        if b_name not in bone_name_to_node:
            continue
        quats = np.array([_quat_from_euler_xyz(a, 0.0, 0.0) for a in angles], dtype=np.float32)
        q_bv = _append_bin(gltf_json, bin_buf, quats.tobytes())
        q_acc = len(gltf_json["accessors"])
        gltf_json["accessors"].append({"bufferView": q_bv, "componentType": 5126, "count": 5, "type": "VEC4"})
        samp_idx = len(samplers)
        samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
        channels.append({"sampler": samp_idx, "target": {"node": bone_name_to_node[b_name], "path": "rotation"}})

    gltf_json["animations"] = [{
        "name": "walk_and_shoulder_bend",
        "channels": channels,
        "samplers": samplers,
    }]

    if "panels" in rig_data:
        from img_sculptor.pipeline.motion import append_clip, bake_motion
        motion = bake_motion(verts, joints, weights, rig_data)
        append_clip(gltf_json, bin_buf, mesh, skin_node_idx, bone_name_to_node, motion, rig_data)
    gltf_json["buffers"][0]["byteLength"] = len(bin_buf)
    _write_glb(glb_path, gltf_json, bin_buf)


def evaluate_skinned_deformation(glb_path: Path) -> Dict[str, Any]:
    """Evaluate Linear Blend Skinning (LBS) at animation keyframes to verify real limb & shoulder motion."""
    gltf_json, bin_buf = _read_glb(glb_path)
    skins = gltf_json.get("skins", [])
    animations = gltf_json.get("animations", [])
    nodes = gltf_json.get("nodes", [])

    if not skins or not animations:
        return {"ok": False, "reason": "Missing skin or animation"}

    skin = skins[0]
    joint_nodes = skin["joints"]
    ibms = _read_accessor(gltf_json, bin_buf, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    # glTF matrices are column-major -> transpose for row-major numpy matmul
    ibms = np.transpose(ibms, (0, 2, 1))

    # Build parent lookup among nodes
    parent_of: Dict[int, int] = {}
    for p_idx, n in enumerate(nodes):
        for c_idx in n.get("children", []):
            parent_of[c_idx] = p_idx

    # Evaluate across both keyframe 1 (t=0.5s) and keyframe 3 (t=1.5s) for full walk + shoulder swing
    # Viewers may place the baked dynamics clip first. This check exercises
    # the original joint-only test clip. Secondary motion is checked separately.
    anim = next((a for a in animations if a.get("name") == "walk_and_shoulder_bend"), animations[0])
    skin_node = next(n for n in nodes if n.get("name") == "skin")
    prim = gltf_json["meshes"][skin_node["mesh"]]["primitives"][0]
    verts = _read_accessor(gltf_json, bin_buf, prim["attributes"]["POSITION"])
    j_idx = _read_accessor(gltf_json, bin_buf, prim["attributes"]["JOINTS_0"])
    w_arr = _read_accessor(gltf_json, bin_buf, prim["attributes"]["WEIGHTS_0"])
    weight_norm_err = float(np.max(np.abs(np.sum(w_arr, axis=1) - 1.0)))
    v_hom = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float32)], axis=1)

    max_disp_overall = 0.0
    mean_disp_overall = 0.0
    finite_ok = True

    for kf_idx in (1, 3):
        rot_at_k: Dict[int, np.ndarray] = {}
        for ch in anim["channels"]:
            if ch["target"]["path"] != "rotation":
                continue
            samp = anim["samplers"][ch["sampler"]]
            quats = _read_accessor(gltf_json, bin_buf, samp["output"])
            rot_at_k[ch["target"]["node"]] = quats[kf_idx]

        world_mats: Dict[int, np.ndarray] = {}

        def get_world(n_idx: int) -> np.ndarray:
            if n_idx in world_mats:
                return world_mats[n_idx]
            node = nodes[n_idx]
            t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32)
            q = rot_at_k.get(n_idx, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            local_m = _quat_to_mat4(q, t)
            w_m = get_world(parent_of[n_idx]) @ local_m if n_idx in parent_of else local_m
            world_mats[n_idx] = w_m
            return w_m

        joint_mats = np.array([get_world(jn) @ ibms[i] for i, jn in enumerate(joint_nodes)], dtype=np.float32)
        deformed = np.zeros_like(verts)
        for k in range(4):
            mk = joint_mats[j_idx[:, k]]
            transformed = np.einsum("nij,nj->ni", mk, v_hom)[:, :3]
            deformed += w_arr[:, k:k + 1] * transformed

        finite_ok = finite_ok and bool(np.all(np.isfinite(deformed)))
        disp = np.linalg.norm(deformed - verts, axis=1)
        max_disp_overall = max(max_disp_overall, float(np.max(disp)))
        mean_disp_overall = max(mean_disp_overall, float(np.mean(disp)))

    return {
        "ok": finite_ok and weight_norm_err < 1e-3 and max_disp_overall > 0.03,
        "weight_norm_max_error": round(weight_norm_err, 6),
        "max_vertex_displacement_m": round(max_disp_overall, 4),
        "mean_vertex_displacement_m": round(mean_disp_overall, 4),
        "finite_after_lbs": finite_ok,
    }


def validate_glb_with_khronos(glb_path: Path) -> Optional[Dict[str, Any]]:
    """Run Khronos glTF-Validator via tools/validate_glb.mjs if Node & gltf-validator are installed."""
    import shutil
    import subprocess

    package = Path(__file__).resolve().parents[1]
    script = package / "resources" / "validate_glb.mjs"
    configured = os.environ.get("IMG_SCULPTOR_VALIDATOR_DIR")
    if not configured:
        return None  # External conformance is opt-in, including in CI.
    tool_dir = Path(configured).expanduser().resolve()
    node_bin = shutil.which("node")
    available = node_bin and (tool_dir / "node_modules" / "gltf-validator").is_dir()
    if not available:
        return {"execution_error": "Configured Khronos validator is unavailable."}
    try:
        proc = subprocess.run(
            [node_bin, str(script), str(glb_path), str(tool_dir)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        result = json.loads(proc.stdout)
        if proc.returncode not in (0, 2) or not isinstance(result, dict):
            raise ValueError("Unexpected validator result.")
        if not isinstance(result.get("valid"), bool) or type(result.get("numErrors")) is not int:
            raise ValueError("Malformed validator result.")
        if proc.returncode != (0 if result["valid"] and result["numErrors"] == 0 else 2):
            raise ValueError("Validator exit code disagrees with its report.")
        return result
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"execution_error": f"Khronos validator failed: {type(exc).__name__}."}


def _validate_anatomy(doc, buf, bindings):
    """Check both internal layers against the rig and the visible surface."""
    nodes = doc["nodes"]
    meshes = {n["name"]: n for n in nodes if "mesh" in n and "name" in n}
    if set(bindings) != {"muscles", "skeleton"} or meshes["skin"].get("skin") != 0:
        raise ValueError("Missing anatomy layers or shared rig.")
    joint_names = [nodes[i]["name"] for i in doc["skins"][0]["joints"]]
    for layer, ranges in bindings.items():
        node = meshes[layer]
        if node.get("skin") != 0:
            raise ValueError("Unbound anatomy layer.")
        primitive, = doc["meshes"][node["mesh"]]["primitives"]
        attrs = primitive["attributes"]
        p, j, w = [_read_accessor(doc, buf, attrs[key]) for key in ("POSITION", "JOINTS_0", "WEIGHTS_0")]
        if (not len(p) or not np.isfinite(p).all() or j.shape != (len(p), 4) or w.shape != j.shape
                or not np.all(w[:, 0] == 1) or np.any(w[:, 1:]) or np.any(j[:, 1:])):
            raise ValueError("Invalid rigid anatomy weights.")
        start = 0
        for stop, joint, _ in ranges:
            if (type(stop) is not int or not start < stop <= len(p)
                    or not np.all(j[start:stop, 0] == joint_names.index("joint_"+joint))):
                raise ValueError("Mismatched anatomical joint.")
            start = stop
        if start != len(p):
            raise ValueError("Incomplete anatomy bindings.")


def verify_skinned_glb(glb_path: Path, *, anatomy_bindings=None) -> Dict[str, Any]:
    """Parse GLB and verify genuine skinning, morph targets, weights, joints, and animation clip."""
    gltf_json, binary = _read_glb(glb_path)
    if anatomy_bindings is not None:
        _validate_anatomy(gltf_json, binary, anatomy_bindings)
    skins = gltf_json.get("skins", [])
    animations = gltf_json.get("animations", [])
    has_joints_attr = False
    has_weights_attr = False
    morph_count = 0
    for mesh in gltf_json.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "JOINTS_0" in attrs:
                has_joints_attr = True
            if "WEIGHTS_0" in attrs:
                has_weights_attr = True
            morph_count = max(morph_count, len(prim.get("targets", [])))

    lbs_check = evaluate_skinned_deformation(glb_path) if skins and animations else {"ok": False}

    return {
        "skin_count": len(skins),
        "joint_count": len(skins[0].get("joints", [])) if skins else 0,
        "has_joints_0": has_joints_attr,
        "has_weights_0": has_weights_attr,
        "morph_target_count": morph_count,
        "animation_count": len(animations),
        "animation_names": [a.get("name") for a in animations],
        "lbs_deformation_check": lbs_check,
    }

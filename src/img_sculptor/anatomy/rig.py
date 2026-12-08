"""Biomechanical skeletal rig hierarchy and joint movement constraints."""

from __future__ import annotations

from typing import Any, Dict, List
from img_sculptor.anatomy.proportions import AnatomicalLandmarks


JOINT_HIERARCHY: List[Dict[str, Any]] = [
    {"name": "root", "parent": None, "limits_deg": {"x": [0, 0], "y": [-180, 180], "z": [0, 0]}},
    {"name": "pelvis", "parent": "root", "limits_deg": {"x": [-35, 35], "y": [-40, 40], "z": [-25, 25]}},
    {"name": "spine_lumbar", "parent": "pelvis", "limits_deg": {"x": [-25, 45], "y": [-30, 30], "z": [-25, 25]}},
    {"name": "spine_thoracic", "parent": "spine_lumbar", "limits_deg": {"x": [-20, 35], "y": [-35, 35], "z": [-20, 20]}},
    {"name": "neck", "parent": "spine_thoracic", "limits_deg": {"x": [-40, 50], "y": [-65, 65], "z": [-40, 40]}},
    {"name": "head", "parent": "neck", "limits_deg": {"x": [-25, 30], "y": [-35, 35], "z": [-20, 20]}},
    {"name": "clavicle_L", "parent": "spine_thoracic", "limits_deg": {"x": [-10, 10], "y": [-15, 15], "z": [-10, 25]}},
    {"name": "clavicle_R", "parent": "spine_thoracic", "limits_deg": {"x": [-10, 10], "y": [-15, 15], "z": [-25, 10]}},
    {"name": "shoulder_L", "parent": "clavicle_L", "limits_deg": {"x": [-60, 165], "y": [-85, 85], "z": [-30, 160]}},
    {"name": "shoulder_R", "parent": "clavicle_R", "limits_deg": {"x": [-60, 165], "y": [-85, 85], "z": [-160, 30]}},
    {"name": "elbow_L", "parent": "shoulder_L", "limits_deg": {"x": [0, 145], "y": [-85, 85], "z": [-5, 5]}},
    {"name": "elbow_R", "parent": "shoulder_R", "limits_deg": {"x": [0, 145], "y": [-85, 85], "z": [-5, 5]}},
    {"name": "wrist_L", "parent": "elbow_L", "limits_deg": {"x": [-70, 75], "y": [-20, 20], "z": [-20, 35]}},
    {"name": "wrist_R", "parent": "elbow_R", "limits_deg": {"x": [-70, 75], "y": [-20, 20], "z": [-35, 20]}},
    {"name": "hip_L", "parent": "pelvis", "limits_deg": {"x": [-120, 30], "y": [-45, 45], "z": [-25, 45]}},
    {"name": "hip_R", "parent": "pelvis", "limits_deg": {"x": [-120, 30], "y": [-45, 45], "z": [-45, 25]}},
    {"name": "knee_L", "parent": "hip_L", "limits_deg": {"x": [-5, 140], "y": [-10, 10], "z": [-3, 3]}},
    {"name": "knee_R", "parent": "hip_R", "limits_deg": {"x": [-5, 140], "y": [-10, 10], "z": [-3, 3]}},
    {"name": "ankle_L", "parent": "knee_L", "limits_deg": {"x": [-45, 25], "y": [-20, 20], "z": [-20, 25]}},
    {"name": "ankle_R", "parent": "knee_R", "limits_deg": {"x": [-45, 25], "y": [-20, 20], "z": [-25, 20]}},
]


def build_rig_metadata(landmarks: AnatomicalLandmarks) -> Dict[str, Any]:
    """Assemble anatomical rig definition with 3D joint positions and biomechanical limits."""
    bones = []
    for spec in JOINT_HIERARCHY:
        name = spec["name"]
        pos = landmarks.joints[name]
        bones.append({
            "name": name,
            "parent": spec["parent"],
            "position": [round(float(c), 5) for c in pos],
            "limits_deg": spec["limits_deg"],
        })
    return {
        "coordinate_system": "Y_UP_RIGHT_HANDED_METERS",
        "bone_count": len(bones),
        "bones": bones,
    }

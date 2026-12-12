"""Procedural body proportions and anatomical landmarks (meters, Y-up)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np

from img_sculptor.core.schemas import AnatomyGenome, PosePreset


@dataclass(frozen=True)
class AnatomicalLandmarks:
    """3D joint & landmark coordinates (meters, Y-up, feet at y=0, facing +Z)."""

    total_height: float
    head_height: float
    head_width: float
    head_depth: float

    # Vertical levels (Y)
    y_ankle: float
    y_knee: float
    y_hip: float
    y_pelvis_top: float
    y_navel: float
    y_chest: float
    y_shoulder: float
    y_neck_base: float
    y_chin: float
    y_eye: float
    y_crown: float

    # Widths / half-widths (X)
    half_shoulder: float
    half_chest: float
    half_waist: float
    half_hip: float

    # Depths (Z)
    depth_chest: float
    depth_waist: float
    depth_pelvis: float

    # Joint centers (x, y, z)
    joints: Dict[str, Tuple[float, float, float]]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def compute_landmarks(genome: AnatomyGenome) -> AnatomicalLandmarks:
    """Compute anatomically grounded 3D landmarks from an AnatomyGenome."""
    h = genome.height_cm / 100.0
    dim = genome.biological_dimorphism  # 0 gracile .. 1 robust
    limb_f = genome.limb_length_factor
    fat = genome.body_fat
    mus = genome.muscle_mass

    # Keep the adult head-height prior bounded across the supported stature range.
    head_h = h / _lerp(7.6, 8.0, min(1., max(0., (h - 1.55) / .40)))
    head_w = head_h * 0.68 * genome.cranial_width_factor
    head_d = head_h * 0.84

    # Vertical anatomical landmarks (proportional to height & limb factor)
    y_ankle = 0.045 * h
    # A literal leg multiplier can move the hip above the lumbar joint.
    # Saturate the length response, then distribute the remaining torso
    # between pelvis and shoulders while preserving the neutral proportions.
    leg_delta = .047 * math.tanh(.48*(limb_f-1)/.047)
    y_hip = (.525 + leg_delta) * h
    y_knee = (y_ankle + y_hip) / 2
    y_pelvis_top = y_hip + 0.065 * h
    y_navel = (.605 + .78*leg_delta) * h
    y_chest = (.725 + .30*leg_delta) * h
    y_shoulder = 0.818 * h
    y_neck_base = 0.840 * h
    y_chin = h - head_h
    y_eye = h - 0.48 * head_h
    y_crown = h

    # Breadths (half-widths in meters)
    base_hip_half = h * _lerp(0.102, 0.092, dim) * (1.0 + 0.25 * fat + 0.06 * mus)
    half_hip = base_hip_half
    half_shoulder = base_hip_half * genome.shoulder_to_hip_ratio * (1.0 + 0.14 * mus)
    half_chest = half_shoulder * _lerp(0.76, 0.82, dim) * (1.0 + 0.10 * mus + 0.12 * fat)
    half_waist = half_hip * _lerp(0.74, 0.86, dim) * (1.0 + 0.45 * fat)

    depth_chest = h * _lerp(0.115, 0.132, dim) * (1.0 + 0.16 * mus + 0.25 * fat)
    depth_waist = h * 0.105 * (1.0 + 0.55 * fat)
    depth_pelvis = h * 0.120 * (1.0 + 0.30 * fat + 0.08 * mus)

    # Pose-driven arm & leg angles
    arm_abduction_deg = 18.0
    if genome.pose == PosePreset.T_POSE:
        arm_abduction_deg = 86.0
    elif genome.pose == PosePreset.CONTRAPPOSTO:
        arm_abduction_deg = 12.0
    elif genome.pose == PosePreset.ATHLETIC:
        arm_abduction_deg = 24.0

    arm_rad = math.radians(arm_abduction_deg)
    upper_arm_len = 0.186 * h * limb_f
    forearm_len = 0.146 * h * limb_f

    hip_x = half_hip * 0.54
    knee_x = hip_x * (0.94 if genome.pose != PosePreset.ATHLETIC else 1.15)
    ankle_x = hip_x * (0.90 if genome.pose != PosePreset.ATHLETIC else 1.25)

    sh_x = half_shoulder * 0.94
    sh_y = y_shoulder

    unit = h/1.75
    el_z = (-.015 if genome.pose != PosePreset.ATHLETIC else -.03)*unit
    shoulder_z = -.01*unit
    upper_span = math.sqrt(upper_arm_len**2-(el_z-shoulder_z)**2)
    el_x = sh_x + math.sin(arm_rad) * upper_span
    el_y = sh_y - math.cos(arm_rad) * upper_span

    wr_rad = arm_rad * 0.82
    wr_z = (.035 if genome.pose == PosePreset.A_POSE else (.08 if genome.pose == PosePreset.ATHLETIC else 0.))*unit
    lower_span = math.sqrt(forearm_len**2-(wr_z-el_z)**2)
    wr_x = el_x + math.sin(wr_rad) * lower_span
    wr_y = el_y - math.cos(wr_rad) * lower_span

    pelvis_shift_x = 0.022 if genome.pose == PosePreset.CONTRAPPOSTO else 0.0

    joints: Dict[str, Tuple[float, float, float]] = {
        "root": (0.0, 0.0, 0.0),
        "pelvis": (pelvis_shift_x, y_hip + 0.03 * h, 0.0),
        "spine_lumbar": (pelvis_shift_x * 0.5, y_navel, -0.01),
        "spine_thoracic": (0.0, y_chest, -0.015),
        "neck": (0.0, y_neck_base, -0.005),
        "head": (0.0, y_eye, 0.01),
        "clavicle_L": (0.03, y_neck_base - 0.01, 0.02),
        "clavicle_R": (-0.03, y_neck_base - 0.01, 0.02),
        "shoulder_L": (sh_x, sh_y, shoulder_z),
        "shoulder_R": (-sh_x, sh_y, shoulder_z),
        "elbow_L": (el_x, el_y, el_z),
        "elbow_R": (-el_x, el_y, el_z),
        "wrist_L": (wr_x, wr_y, wr_z),
        "wrist_R": (-wr_x, wr_y, wr_z),
        "hip_L": (hip_x + pelvis_shift_x, y_hip, 0.0),
        "hip_R": (-hip_x + pelvis_shift_x, y_hip, 0.0),
        "knee_L": (knee_x, y_knee, 0.012),
        "knee_R": (-knee_x, y_knee, 0.012),
        "ankle_L": (ankle_x, y_ankle, -0.01),
        "ankle_R": (-ankle_x, y_ankle, -0.01),
    }

    return AnatomicalLandmarks(
        total_height=h,
        head_height=head_h,
        head_width=head_w,
        head_depth=head_d,
        y_ankle=y_ankle,
        y_knee=y_knee,
        y_hip=y_hip,
        y_pelvis_top=y_pelvis_top,
        y_navel=y_navel,
        y_chest=y_chest,
        y_shoulder=y_shoulder,
        y_neck_base=y_neck_base,
        y_chin=y_chin,
        y_eye=y_eye,
        y_crown=y_crown,
        half_shoulder=half_shoulder,
        half_chest=half_chest,
        half_waist=half_waist,
        half_hip=half_hip,
        depth_chest=depth_chest,
        depth_waist=depth_waist,
        depth_pelvis=depth_pelvis,
        joints=joints,
    )

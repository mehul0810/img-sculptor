"""Typed contracts and schemas for img-sculptor."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QualityProfile(str, Enum):
    DRAFT = "draft"
    BALANCED = "balanced"
    HIGH = "high"
    ULTRA = "ultra"
    PRODUCTION = "production"


class RenderBackend(str, Enum):
    AUTO = "auto"
    SOFTWARE = "software"
    BLENDER = "blender"


class GeneratorMode(str, Enum):
    AUTO = "auto"
    CLOTHED = "clothed"
    MANNEQUIN = "mannequin"


class PosePreset(str, Enum):
    A_POSE = "a_pose"
    T_POSE = "t_pose"
    CONTRAPPOSTO = "contrapposto"
    ATHLETIC = "athletic"


class QualificationLevel(str, Enum):
    L0_FUNCTIONAL = "L0"
    L1_STRUCTURALLY_VALID = "L1"
    L2_PRODUCTION_PREPARED = "L2"
    L3_HIGH_FIDELITY = "L3"
    L4_DYNAMIC_REALISM = "L4"
    L5_AAA_QUALIFIED = "L5"


class AnatomyGenome(BaseModel):
    """Parametric and anatomical specification for a 3D human character."""

    # Global proportions
    height_cm: float = Field(default=175.0, ge=120.0, le=220.0)
    biological_dimorphism: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="0.0 = gracile/female-typical pelvic-shoulder ratio, 1.0 = robust/male-typical",
    )
    age_years: float = Field(default=28.0, ge=18.0, le=85.0)
    shoulder_to_hip_ratio: float = Field(default=1.22, ge=0.85, le=1.65)
    limb_length_factor: float = Field(default=1.0, ge=0.85, le=1.18)

    # Body composition & musculature
    muscle_mass: float = Field(default=0.55, ge=0.0, le=1.0)
    muscle_definition: float = Field(default=0.60, ge=0.0, le=1.0)
    body_fat: float = Field(default=0.18, ge=0.05, le=0.45)

    # Cranial & facial anatomy
    cranial_width_factor: float = Field(default=1.0, ge=0.85, le=1.15)
    jaw_prominence: float = Field(default=0.55, ge=0.0, le=1.0)
    cheekbone_prominence: float = Field(default=0.55, ge=0.0, le=1.0)
    nose_bridge_height: float = Field(default=0.5, ge=0.0, le=1.0)
    lip_fullness: float = Field(default=0.5, ge=0.0, le=1.0)

    # Dermal & eye materials
    skin_melanin: float = Field(default=0.35, ge=0.0, le=1.0)
    skin_undertone_warmth: float = Field(default=0.55, ge=0.0, le=1.0)
    pore_detail: float = Field(default=0.65, ge=0.0, le=1.0)
    face_resolution: Literal[1024, 2048, 4096, 8192] | None = None
    skin_template: Literal["auto", "adult_a", "adult_b", "mature"] = "auto"
    skin_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    subsurface_scattering: float = Field(default=0.70, ge=0.0, le=1.0)
    iris_hue: str = Field(default="hazel", description="hazel, brown, blue, green, amber, grey")

    # Pose
    pose: PosePreset = Field(default=PosePreset.A_POSE)


class ReferenceAnalysis(BaseModel):
    """Strictly separates observed reference facts from inferred statistical priors."""

    has_reference_image: bool = False
    image_path: Optional[str] = None
    image_resolution: Optional[List[int]] = None
    observed: Dict[str, Any] = Field(default_factory=dict)
    inferred: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)


class HardwareProfile(BaseModel):
    """Detected host hardware and software capabilities."""

    external_tools_probed: bool = True
    os_name: str
    arch: str
    cpu_count: int
    ram_gb: float
    is_apple_silicon: bool
    metal_available: bool
    metal4_supported: bool = False
    metalfx_spatial_supported: bool = False
    metalfx_temporal_supported: bool = False
    gpu_device_name: Optional[str] = None
    gpu_max_working_set_gb: Optional[float] = None
    cuda_available: bool
    python_version: str
    blender_path: Optional[str] = None
    blender_version: Optional[str] = None
    recommended_profile: QualityProfile


class DefectItem(BaseModel):
    code: str
    severity: str  # "info" | "warning" | "error"
    region: str
    message: str
    suggested_fix: str


class QualityReport(BaseModel):
    """Quantitative evaluation and evidence-backed qualification level."""

    qualification_level: QualificationLevel
    passed_gates: List[str] = Field(default_factory=list)
    failed_gates: List[str] = Field(default_factory=list)
    skipped_gates: Dict[str, str] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    defects: List[DefectItem] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class ReferenceEvidence(BaseModel):
    mask: str
    mask_sha256: str
    input_sha256: str
    role: str


class AssetPackageManifest(BaseModel):
    """Standardized self-contained output package manifest."""

    asset_id: str
    created_at: str
    prompt: str
    generator_mode: str = "procedural_mannequin_fallback"
    quality_profile: QualityProfile
    genome: AnatomyGenome
    reference_analysis: ReferenceAnalysis
    hardware: HardwareProfile
    quality_report: QualityReport
    artifacts: Dict[str, str] = Field(default_factory=dict)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    reference_source: str = "none"
    reference_evidence: Dict[str, ReferenceEvidence] = Field(default_factory=dict)
    locked_genome_fields: List[str] = Field(default_factory=list)
    render_backend_requested: str = "auto"
    atlas_anatomy: bool = False
    simulate: bool = False
    trace_samples: int = Field(default=0, ge=0, le=32)
    parent_asset_id: Optional[str] = None
    refinement_status: Optional[str] = None

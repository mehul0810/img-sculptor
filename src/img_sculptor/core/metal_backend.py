"""Apple Silicon Metal 4 and MetalFX native GPU acceleration bridge."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from img_sculptor.core.config import data_directory


SWIFT_SRC = Path(__file__).resolve().parents[1] / "resources" / "img_sculptor_metal.swift"


@dataclass(frozen=True)
class MetalCapabilities:
    available: bool
    device_name: str
    has_unified_memory: bool
    max_working_set_gb: float
    supports_metal3: bool
    supports_metal4: bool
    supports_metalfx_spatial: bool
    supports_metalfx_temporal: bool


_DEFAULT_UNAVAILABLE = MetalCapabilities(
    available=False,
    device_name="none",
    has_unified_memory=False,
    max_working_set_gb=0.0,
    supports_metal3=False,
    supports_metal4=False,
    supports_metalfx_spatial=False,
    supports_metalfx_temporal=False,
)


def ensure_metal_binary() -> Optional[Path]:
    """Return path to compiled Metal 4/MetalFX helper, compiling on-demand on macOS if needed."""
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return None
    if not SWIFT_SRC.exists() or shutil.which("xcrun") is None:
        return None
    try:
        source_hash = hashlib.sha256(SWIFT_SRC.read_bytes()).hexdigest()[:16]
        cache = data_directory() / "native"
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        binary = cache / f"img-sculptor-metal-{source_hash}"
        if binary.is_file():
            return binary
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            candidate = Path(directory) / "img-sculptor-metal"
            _compile_metal(candidate)
            os.replace(candidate, binary)
        return binary
    except (OSError, subprocess.SubprocessError):
        return None


def _compile_metal(candidate: Path) -> None:
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-O",
            "-module-cache-path", str(candidate.parent / "module-cache"),
            "-framework", "Metal",
            "-framework", "MetalFX",
            "-framework", "CoreGraphics",
            "-framework", "ImageIO",
            "-framework", "UniformTypeIdentifiers",
            "-framework", "Vision",
            str(SWIFT_SRC),
            "-o",
            str(candidate),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def query_metal_capabilities() -> MetalCapabilities:
    """Query Apple Silicon Metal 4 and MetalFX device capabilities."""
    bin_path = ensure_metal_binary()
    if bin_path is None:
        return _DEFAULT_UNAVAILABLE
    try:
        out = subprocess.check_output([str(bin_path), "info"], text=True, timeout=5)
        data = json.loads(out)
        return MetalCapabilities(
            available=bool(data.get("available", False)),
            device_name=str(data.get("device_name", "none")),
            has_unified_memory=bool(data.get("has_unified_memory", False)),
            max_working_set_gb=float(data.get("max_working_set_gb", 0.0)),
            supports_metal3=bool(data.get("supports_metal3", False)),
            supports_metal4=bool(data.get("supports_metal4", False)),
            supports_metalfx_spatial=bool(data.get("supports_metalfx_spatial", False)),
            supports_metalfx_temporal=bool(data.get("supports_metalfx_temporal", False)),
        )
    except Exception:
        return _DEFAULT_UNAVAILABLE


def metalfx_upscale(input_png: Path, output_png: Path, width: int, height: int) -> bool:
    """Upscale an image on Apple Silicon GPU using MTLFXSpatialScaler. Returns True on success."""
    bin_path = ensure_metal_binary()
    if bin_path is None:
        return False
    try:
        subprocess.run(
            [str(bin_path), "upscale", str(input_png), str(output_png), str(width), str(height)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return output_png.exists() and output_png.stat().st_size > 0
    except Exception:
        return False


def vision_analyze_image(image_path: Path) -> Optional[dict]:
    """Run Apple Vision body pose & face detection when on macOS, returning None otherwise."""
    bin_path = ensure_metal_binary()
    if bin_path is None:
        return None
    try:
        out = subprocess.check_output(
            [str(bin_path), "analyze-image", str(image_path)],
            text=True,
            timeout=15,
        )
        data = json.loads(out)
        if data.get("vision_available"):
            return data
        return None
    except Exception:
        return None

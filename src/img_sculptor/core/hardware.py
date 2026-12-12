"""Hardware and runtime environment discovery."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional, Tuple

from img_sculptor.core.config import data_directory
from img_sculptor.core.metal_backend import query_metal_capabilities
from img_sculptor.core.schemas import HardwareProfile, QualityProfile


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        try:
            size = ctypes.c_uint64()
            length = ctypes.c_size_t(ctypes.sizeof(size))
            status = ctypes.CDLL(None).sysctlbyname(
                b"hw.memsize", ctypes.byref(size), ctypes.byref(length), None, 0
            )
            if status == 0 and size.value:
                return round(size.value / (1024 ** 3), 2)
        except (AttributeError, OSError):
            pass
    elif system == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
        except Exception:
            pass
    return 8.0


def _detect_blender() -> Tuple[Optional[str], Optional[str]]:
    candidates = [
        shutil.which("blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/local/bin/blender",
    ]
    for path in candidates:
        if path and Path(path).exists():
            try:
                out = subprocess.check_output([path, "--version"], text=True, timeout=5)
                first_line = out.strip().splitlines()[0] if out.strip() else "unknown"
                return str(path), first_line
            except Exception:
                return str(path), None
    return None, None


def _detect_cuda() -> bool:
    probe = shutil.which("nvidia-smi")
    if probe is None:
        return False
    try:
        return bool(subprocess.check_output([probe, "-L"], text=True, timeout=5).strip().startswith("GPU "))
    except (OSError, subprocess.SubprocessError):
        return False


def readiness_checks() -> dict[str, bool]:
    """Check the core runtime, Studio resources, and local write access."""
    required = ("numpy", "scipy", "trimesh", "pillow", "fastapi", "uvicorn", "python-multipart", "pydantic")
    checks = {"python_supported": sys.version_info >= (3, 11)}
    for distribution in required:
        try:
            version(distribution)
        except PackageNotFoundError:
            checks[distribution] = False
        else:
            checks[distribution] = True
    studio = Path(__file__).resolve().parents[1] / "resources" / "studio"
    checks["anatomy_resources"] = all((studio.parent / name).is_file()
                                      for name in ("head.npz", "hand.npz", "pigments.npz", "skin_relief.npz"))
    checks["studio_resources"] = all((studio / path).is_file() for path in (
        "index.html", "vendor/build/three.module.min.js", "vendor/build/three.core.min.js",
        "vendor/controls/OrbitControls.js", "vendor/loaders/GLTFLoader.js", "vendor/utils/BufferGeometryUtils.js",
    ))
    try:
        data_directory().mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=data_directory()):
            checks["data_directory_writable"] = True
    except OSError:
        checks["data_directory_writable"] = False
    return checks


def inspect_hardware(*, probe_tools: bool = False) -> HardwareProfile:
    """Inspect the host in process. Only explicit diagnostics probe optional tools."""
    os_name = platform.system()
    arch = platform.machine().lower()
    cpu_count = os.cpu_count() or 4
    ram_gb = _detect_ram_gb()
    is_apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    metal_caps = query_metal_capabilities() if probe_tools and is_apple_silicon else None
    metal_available = bool(metal_caps.available) if metal_caps else False
    cuda_available = _detect_cuda() if probe_tools else False
    blender_path, blender_version = _detect_blender() if probe_tools else (None, None)

    if ram_gb >= 24.0 and (is_apple_silicon or cuda_available):
        recommended = QualityProfile.ULTRA
    elif ram_gb >= 12.0:
        recommended = QualityProfile.HIGH
    else:
        recommended = QualityProfile.BALANCED

    return HardwareProfile(
        external_tools_probed=probe_tools,
        os_name=os_name,
        arch=arch,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        is_apple_silicon=is_apple_silicon,
        metal_available=metal_available,
        metal4_supported=bool(metal_caps.supports_metal4) if metal_caps else False,
        metalfx_spatial_supported=bool(metal_caps.supports_metalfx_spatial) if metal_caps else False,
        metalfx_temporal_supported=bool(metal_caps.supports_metalfx_temporal) if metal_caps else False,
        gpu_device_name=metal_caps.device_name if (metal_caps and metal_caps.available) else None,
        gpu_max_working_set_gb=metal_caps.max_working_set_gb if (metal_caps and metal_caps.available) else None,
        cuda_available=cuda_available,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        blender_path=blender_path,
        blender_version=blender_version,
        recommended_profile=recommended,
    )

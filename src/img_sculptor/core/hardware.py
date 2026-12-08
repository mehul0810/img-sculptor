"""Hardware and runtime environment discovery."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from img_sculptor.core.metal_backend import query_metal_capabilities
from img_sculptor.core.schemas import HardwareProfile, QualityProfile


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024 ** 3), 2)
        except Exception:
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
    return shutil.which("nvidia-smi") is not None


def inspect_hardware() -> HardwareProfile:
    """Inspect current host hardware, RAM, acceleration, and Blender availability."""
    os_name = platform.system()
    arch = platform.machine().lower()
    cpu_count = os.cpu_count() or 4
    ram_gb = _detect_ram_gb()
    is_apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    metal_caps = query_metal_capabilities() if is_apple_silicon else None
    metal_available = bool(metal_caps.available) if metal_caps else is_apple_silicon
    cuda_available = _detect_cuda()
    blender_path, blender_version = _detect_blender()

    if ram_gb >= 24.0 and (is_apple_silicon or cuda_available):
        recommended = QualityProfile.ULTRA
    elif ram_gb >= 12.0:
        recommended = QualityProfile.HIGH
    else:
        recommended = QualityProfile.BALANCED

    return HardwareProfile(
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

"""Tests for hardware discovery and Metal 4 / MetalFX bridge."""

from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.metal_backend import query_metal_capabilities


def test_hardware_inspection():
    hw = inspect_hardware()
    assert hw.cpu_count >= 1
    assert hw.ram_gb > 0
    assert hw.os_name in ("Darwin", "Linux", "Windows")
    assert hw.recommended_profile is not None


def test_metal_capabilities_query_does_not_crash():
    caps = query_metal_capabilities()
    assert isinstance(caps.available, bool)
    assert isinstance(caps.supports_metal4, bool)
    assert isinstance(caps.supports_metalfx_spatial, bool)

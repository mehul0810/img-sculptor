"""Security, path traversal, and provenance tests."""

from pathlib import Path
import pytest

from img_sculptor.core.provenance import safe_resolve_path, validate_image_file


def test_path_traversal_blocked(tmp_path: Path):
    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path / ".." / "etc" / "passwd", base_dir=tmp_path)


def test_invalid_image_extension_rejected(tmp_path: Path):
    bad = tmp_path / "script.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        validate_image_file(bad)

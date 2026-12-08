"""Security, input validation, path-traversal protection, and asset provenance."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MB


def safe_resolve_path(user_path: str | Path, base_dir: Optional[Path] = None) -> Path:
    """Resolve a path and prevent directory traversal outside base_dir if provided."""
    p = Path(user_path).expanduser().resolve()
    if base_dir is not None:
        base = base_dir.resolve()
        try:
            p.relative_to(base)
        except ValueError as exc:
            raise ValueError(f"Path '{p}' escapes allowed base directory '{base}'.") from exc
    return p


def validate_image_file(image_path: str | Path) -> Path:
    """Validate that an uploaded/referenced image exists, is an allowed format, and is within size limits."""
    p = Path(image_path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Reference image not found: {p}")
    if p.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension '{p.suffix}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}")
    size = p.stat().st_size
    if size == 0 or size > MAX_IMAGE_BYTES:
        raise ValueError(f"Reference image size {size} bytes is outside valid range (1..{MAX_IMAGE_BYTES}).")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_provenance(
    prompt: str,
    image_path: Optional[Path],
    quality: str,
    providers_used: list[str],
) -> Dict[str, Any]:
    """Build complete asset provenance record for commercial & audit traceability."""
    return {
        "engine": "img-sculptor",
        "engine_version": "0.1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "quality_profile": quality,
        "reference_image": {
            "provided": image_path is not None,
            "filename": image_path.name if image_path else None,
            "sha256": sha256_file(image_path) if image_path else None,
            "processed_locally": True,
        },
        "providers_used": providers_used,
        "license": "MIT (generated output unrestricted for commercial use)",
    }

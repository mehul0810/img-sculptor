"""Save the derived masks needed to replay qualification without source photos."""

from pathlib import Path

from PIL import Image
import numpy as np

from img_sculptor.core.provenance import safe_resolve_path, sha256_file
from img_sculptor.core.schemas import ReferenceEvidence
from img_sculptor.vision.reference_fitter import MASK_SIZE, VIEW_YAWS, ViewSilhouette, describe_mask


def write_evidence(
    package: Path, masks: dict[str, ViewSilhouette], input_hashes: dict[str, str]
) -> dict[str, ReferenceEvidence]:
    if not masks:
        return {}
    root = package / "reference_masks"
    root.mkdir(exist_ok=True)
    evidence = {}
    for name, view in masks.items():
        if name not in VIEW_YAWS:
            raise ValueError(f"Unknown reference view: {name}")
        path = root / f"{name}.png"
        Image.fromarray(view.mask.astype(np.uint8) * 255).save(path)
        evidence[name] = ReferenceEvidence(
            mask=path.relative_to(package).as_posix(),
            mask_sha256=sha256_file(path),
            input_sha256=input_hashes[name],
            role="held_out" if name == "three_quarter" else "fit",
        )
    return evidence


def read_evidence(
    package: Path, evidence: dict[str, ReferenceEvidence]
) -> tuple[dict[str, ViewSilhouette], list[str]]:
    masks = {}
    invalid = []
    for name, item in evidence.items():
        expected_role = "held_out" if name == "three_quarter" else "fit"
        try:
            if name not in VIEW_YAWS or item.role != expected_role or Path(item.mask).is_absolute():
                raise ValueError("Invalid reference evidence metadata.")
            path = safe_resolve_path(package / item.mask, package)
            if path.stat().st_size > 128 * 1024 or sha256_file(path) != item.mask_sha256:
                raise ValueError("Reference evidence changed.")
            with Image.open(path) as image:
                if image.format != "PNG" or any(d > cap for d, cap in zip(image.size, MASK_SIZE)):
                    raise ValueError("Invalid reference mask.")
                masks[name] = describe_mask(name, np.asarray(image.convert("L")) > 127)
        except (ValueError, OSError, SyntaxError):
            invalid.append(name)
    return masks, invalid

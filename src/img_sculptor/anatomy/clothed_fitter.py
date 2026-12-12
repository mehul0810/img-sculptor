"""Reference-driven clothed-human mesh builder, vertex contour fitter, and zoned PBR textures."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
import trimesh

from img_sculptor.anatomy.atlas import SURFACE_LAYOUT, atlas_uv, generate_clothed_textures
from img_sculptor.anatomy.head import build_head
from img_sculptor.anatomy.limbs import build_limbs
from img_sculptor.anatomy.outerwear import build_torso
from img_sculptor.anatomy.proportions import AnatomicalLandmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.reference_fitter import ViewSilhouette, usable_mask, side_direction


@dataclass(frozen=True)
class ClothingSpec:
    has_jacket: bool = False
    has_trousers: bool = False
    has_boots: bool = False
    has_backpack: bool = False
    jacket_rgb: Tuple[int, int, int] = (72, 86, 68)
    trouser_rgb: Tuple[int, int, int] = (54, 58, 66)
    boot_rgb: Tuple[int, int, int] = (46, 36, 30)
    hair_rgb: Tuple[int, int, int] = (48, 34, 24)
    jacket_hem_from_top: float | None = None
    chest_pocket_side: int = 0


def parse_clothing_spec(prompt: str, palette: dict | None = None, *, hem=None) -> ClothingSpec:
    """The default clothed template wears an outdoor outfit. Explicit colors take priority."""
    text = prompt.lower()
    defaults = ClothingSpec()
    swatches = {
        "olive": (100, 99, 74), "green": (61, 93, 68), "brown": (84, 56, 38),
        "black": (31, 29, 30), "dark": (40, 42, 48), "blue": (52, 74, 108),
        "red": (128, 46, 44), "charcoal": (61, 59, 62), "white": (219, 216, 207),
        "grey": (142, 143, 146), "gray": (142, 143, 146), "blonde": (182, 148, 86),
        "silver": (165, 168, 174), "denim": (52, 74, 108), "leather": (84, 56, 38),
    }

    def color(key, items):
        match = re.search(r"\b(" + "|".join(swatches) + r")\s+(?:hiking\s+)?(?:" + items + r")\b", text)
        if match:
            return swatches[match[1]]
        sample = (palette or {}).get(key)
        if isinstance(sample, list) and len(sample) == 3 and all(type(x) is int and 0 <= x <= 255 for x in sample):
            return tuple(sample)
        return getattr(defaults, key)

    pocket = re.search(r"\b(left|right) (?:zip(?:pered)? )?chest pocket\b", text)
    return ClothingSpec(
        has_jacket=True, has_trousers=True, has_boots=True,
        has_backpack=bool(re.search(r"\b(?:survivor|backpack|pack|tactical)\b", text)),
        jacket_rgb=color("jacket_rgb", "jacket|coat|shirt|outfit"),
        trouser_rgb=color("trouser_rgb", "pants|trousers"),
        boot_rgb=color("boot_rgb", "shoes|boots"),
        hair_rgb=color("hair_rgb", "hair"),
        jacket_hem_from_top=hem if type(hem) in (float, int) and .42 <= hem <= .51 else None,
        chest_pocket_side=(1 if pocket[1] == "left" else -1) if pocket else 0,
    )


def build_clothed_human_mesh(
    lm: AnatomicalLandmarks,
    genome: AnatomyGenome,
    clothing: ClothingSpec,
    radial_segments: int = 44,
    face_fit: dict | None = None,
) -> Tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Keep closed garment and anatomical components in one skinned surface."""
    parts = build_torso(lm, genome, clothing, radial_segments)
    for region, mesh, _ in parts:
        mesh.metadata["binding"] = "torso"
    parts.extend(build_limbs(lm, genome, clothing, radial_segments))
    head, eyes = build_head(lm, genome, radial_segments * 2, face_fit)
    parts.extend(head)
    uv = []
    bindings = []
    panels, tail, hardware = [], [], []
    end = 0
    face_range = None
    shell_end = len(parts[0][1].vertices)
    for region, mesh, local in parts:
        for name, start, rows, cols in mesh.metadata.get("panels", []):
            panels.append([name, end+start, rows, cols])
        if "shell_rim" in mesh.metadata:
            start, stop = mesh.metadata["shell_rim"]
            hardware.append([end+start, end+stop])
        if "tail_guide" in mesh.metadata:
            start, stop = mesh.metadata.get("tail_vertex_range", (0, len(mesh.vertices)))
            tail.append([end+start, end+stop, mesh.metadata["tail_guide"]])
        if mesh.metadata.get("binding") == "torso" and region in {"cuff", "zip", "metal", "stitch"}:
            hardware.append([end, end+len(mesh.vertices)])
        if region == "face":
            face_range = [end, end + len(mesh.vertices)]
        uv.append(atlas_uv(region, local))
        if "surface_bindings" in mesh.metadata:
            bindings.extend([end+stop, name] for stop, name in mesh.metadata["surface_bindings"])
            end += len(mesh.vertices)
            continue
        end += len(mesh.vertices)
        binding = mesh.metadata.get("binding", "head")
        if bindings and bindings[-1][1] == binding:
            bindings[-1][0] = end
        else:
            bindings.append([end, binding])
    combined = trimesh.util.concatenate([mesh for _, mesh, _ in parts])
    combined.visual = trimesh.visual.TextureVisuals(uv=np.vstack(uv))
    if clothing.has_jacket:
        from img_sculptor.anatomy.garment_assembly import connect_sleeves
        shell = parts[0][1]
        combined = connect_sleeves(combined, shell.metadata['sleeve_entries'],
                                   shell.metadata['panels'][0][3], panels, lm.total_height)
    combined.metadata.clear()
    combined.metadata.update(surface_bindings=bindings, surface_layout=SURFACE_LAYOUT, face_range=face_range,
                             panels=panels, ponytail=tail, hardware=hardware, shell_end=shell_end,
                             subsurface_scattering=genome.subsurface_scattering)
    return combined, eyes


@dataclass(frozen=True)
class SilhouetteDeformation:
    y_min: float
    y_span: float
    rows: np.ndarray
    scale_x: np.ndarray
    scale_z: np.ndarray
    leg_offset: np.ndarray
    depth_offset: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        fitted = np.array(points, dtype=np.float64, copy=True)
        fraction = (fitted[:, 1] - self.y_min) / self.y_span
        fitted[:, 0] *= np.interp(fraction, self.rows, self.scale_x)
        # Symmetric, continuous displacement of the two leg centrelines.
        # A gradual blend at the midline keeps the pelvis and rig connected.
        shift = np.interp(fraction, self.rows, self.leg_offset)
        fitted[:, 0] += shift * np.tanh(fitted[:, 0] / (.018*self.y_span))
        fitted[:, 2] *= np.interp(fraction, self.rows, self.scale_z)
        fitted[:, 2] += np.interp(fraction, self.rows, self.depth_offset)
        return fitted

    def apply_mesh(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        fitted = mesh.copy()
        fitted.vertices = self.apply(mesh.vertices)
        fitted.fix_normals()
        return fitted


def fit_silhouette_deformation(
    mesh: trimesh.Trimesh, silhouettes: Dict[str, ViewSilhouette],
) -> SilhouetteDeformation:
    """Estimate one bounded row deformation for the body, eyes and skeleton."""
    vertices = mesh.vertices
    y_min = float(vertices[:, 1].min())
    y_span = max(1e-4, float(np.ptp(vertices[:, 1])))
    rows = np.linspace(0.0, 1.0, 48)

    def fit_axis(axis: int, names: tuple[str, ...], upper: float) -> np.ndarray:
        views = [silhouettes[name] for name in names if name in silhouettes and usable_mask(silhouettes[name])]
        scale = np.ones(len(rows))
        if not views:
            return scale
        for index, fraction in enumerate(rows):
            height = y_min + fraction * y_span
            # Compare the observed row to a single height bin. A wider band
            # includes the shoulders in the neck and hands in the upper thigh.
            row = np.abs(vertices[:, 1] - height) <= .5*y_span/(len(rows)-1)
            width = float(np.ptp(vertices[row, axis])) / y_span if np.any(row) else 0
            if width <= 0.03:
                continue
            observed = []
            for view in views:
                _, y0, _, y1 = view.bbox
                span = max(1, y1 - y0)
                observed_row = min(y1, max(y0, round(y1 - fraction * span)))
                xs = np.flatnonzero(view.mask[observed_row])
                if len(xs) >= 2:
                    observed.append((xs[-1] - xs[0] + 1) / span)
            if observed and np.mean(observed) > 0.03:
                scale[index] = np.clip(np.mean(observed) / width, 0.72, upper)
        return gaussian_filter1d(scale, sigma=2.0)

    scale_x = fit_axis(0, ("front", "back"), 1.45)
    scale_z = fit_axis(2, ("side",), 1.55)
    # A depth span alone cannot represent a profile whose chest and lower
    # legs have different fore-aft centers. Estimate a bounded translation of
    # each row relative to the same overall bounding-box center used to align
    # silhouettes. Apply it to every layer and joint via the shared transform.
    depth_offset = np.zeros_like(rows)
    side = silhouettes.get("side")
    if side is not None and usable_mask(side):
        scaled_z = vertices[:, 2] * np.interp(
            (vertices[:, 1]-y_min)/y_span, rows, scale_z
        )
        mesh_center = .5 * (scaled_z.min() + scaled_z.max())
        x0, y0, x1, y1 = side.bbox
        view_center = .5 * (x0+x1)
        view_height = max(1, y1-y0)
        direction = side_direction(side.mask, side.bbox)
        valid = np.zeros(len(rows), dtype=bool)
        for index, fraction in enumerate(rows):
            if not direction or not .1 <= fraction <= .85:
                continue
            row = np.abs(vertices[:, 1]-(y_min+fraction*y_span)) <= .015*y_span
            xs = np.flatnonzero(side.mask[round(y1-fraction*view_height)])
            if np.count_nonzero(row) < 8 or len(xs) < 4:
                continue
            row_z = scaled_z[row]
            observed = direction*(.5*(xs[0]+xs[-1])-view_center)/view_height*y_span
            expected = .5*(row_z.min()+row_z.max())-mesh_center
            depth_offset[index] = np.clip(observed-expected, -.018*y_span, .018*y_span)
            valid[index] = True
        # Interpolate only within the measured region, then taper to zero to
        # keep shoes and the face from inheriting unobserved posture changes.
        if valid.any():
            ids = np.flatnonzero(valid)
            depth_offset[ids[0]:ids[-1]+1] = np.interp(
                rows[ids[0]:ids[-1]+1], rows[ids], depth_offset[ids]
            )
            depth_offset = gaussian_filter1d(depth_offset, sigma=2.0)
    shift = np.zeros_like(rows)
    # A single span cannot distinguish a wide stance from wide trousers.
    # Only infer the gap from two separated, roughly symmetrical leg outlines.
    fronts = [silhouettes[name] for name in ("front", "back")
              if name in silhouettes and usable_mask(silhouettes[name])]
    for index, fraction in enumerate(rows):
        if not fronts or fraction > .425:
            break
        gaps = []
        for view in fronts:
            _, y0, _, y1 = view.bbox
            span = max(1, y1-y0)
            xs = np.flatnonzero(view.mask[round(y1-fraction*span)])
            runs = [run for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1)+1) if len(run) >= 3]
            if len(runs) == 2 and .55 < len(runs[0])/len(runs[1]) < 1.8:
                gaps.append((runs[1][0]-runs[0][-1]-1)/span)
        if not gaps:
            continue
        y = y_min+fraction*y_span
        row = np.abs(vertices[:, 1]-y) < .017*y_span
        if not row.any():
            continue
        x = np.abs(vertices[row, 0])
        # Preserve the established outer edge while moving each ankle outward.
        increment = .5*np.mean(gaps)*y_span - x.min()*scale_x[index]
        shift[index] = np.clip(increment, 0, .018*y_span)
    shift = gaussian_filter1d(shift, sigma=1.6)
    scale_x -= shift/(.108*y_span)
    return SilhouetteDeformation(y_min, y_span, rows, scale_x, scale_z, shift, depth_offset)


def fit_mesh_to_multiview_silhouettes(
    mesh: trimesh.Trimesh, silhouettes: Dict[str, ViewSilhouette],
) -> trimesh.Trimesh:
    return fit_silhouette_deformation(mesh, silhouettes).apply_mesh(mesh)

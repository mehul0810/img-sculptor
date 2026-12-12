"""Bounded tiled software rasterization for local character previews."""
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

def _sample_level(pixels, uv):
    (h, w) = pixels.shape[:2]
    x = uv[:, 0] % 1.0 * (w - 1)
    y = (1.0 - uv[:, 1] % 1.0) * (h - 1)
    (x0, y0) = (x.astype(int), y.astype(int))
    (x1, y1) = (np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1))
    (fx, fy) = ((x - x0)[:, None], (y - y0)[:, None])
    return (pixels[y0, x0] * (1 - fx) * (1 - fy) + pixels[y0, x1] * fx * (1 - fy) + pixels[y1, x0] * (1 - fx) * fy + pixels[y1, x1] * fx * fy) / 255.0

def _mipmaps(image):
    if image is None:
        return None
    image = image.convert('RGB')
    levels = []
    while True:
        levels.append(np.asarray(image, dtype=np.uint8))
        if max(image.size) <= 1:
            return levels
        image = image.resize((max(1, image.width // 2), max(1, image.height // 2)), Image.Resampling.BOX)

def _sample(levels, uv, footprint, bounds=None):
    """Trilinear filtering, constrained to the current chart when available."""
    height, width = levels[0].shape[:2]
    size = max(width, height)
    if bounds is not None:
        # A mip pixel averages a square region. Limit that region before it
        # crosses a neighbouring atlas chart and contaminates its color.
        margin = np.minimum.reduce((uv[:, 0] - bounds[:, 0], bounds[:, 2] - uv[:, 0],
                                    uv[:, 1] - bounds[:, 1], bounds[:, 3] - uv[:, 1]))
        footprint = np.minimum(footprint, np.maximum(1.0 / size, margin * .48))
    lod = np.clip(np.log2(np.maximum(footprint * size, 1.0)), 0, len(levels) - 1)
    low = np.floor(lod).astype(int)
    high = np.minimum(low + 1, len(levels) - 1)
    fraction = (lod - low)[:, None]
    result = np.empty((len(uv), 3), dtype=np.float32)
    for level in np.unique(low):
        selected = low == level
        result[selected] = _sample_level(levels[level], uv[selected]) * (1 - fraction[selected])
    for level in np.unique(high):
        selected = high == level
        result[selected] += _sample_level(levels[level], uv[selected]) * fraction[selected]
    return result


def _chart_bounds(mesh, triangles):
    """Find the local material chart so distant mip samples stay in bounds."""
    from img_sculptor.anatomy.atlas import SURFACE_LAYOUT, _TILES
    if mesh.metadata.get("surface_layout") != SURFACE_LAYOUT:
        return None
    bounds = np.tile([0., 0., 1., 1.], (len(triangles), 1))
    uv = triangles[:, 0]
    for x, y, extent in _TILES.values():
        left, bottom, right, top = x / 8, (8-y-extent) / 8, (x+extent) / 8, (8-y) / 8
        selected = ((uv[:, 0] >= left) & (uv[:, 0] <= right) &
                    (uv[:, 1] >= bottom) & (uv[:, 1] <= top))
        bounds[selected] = left, bottom, right, top
    return bounds


def _skin_chart(bounds):
    """Identify the native atlas's face and skin charts, not color-like pixels."""
    if bounds is None:
        return None
    face = np.all(np.isclose(bounds, [0, .5, .5, 1]), axis=1)
    skin = np.all(np.isclose(bounds, [.75, .25, 1, .5]), axis=1)
    return face | skin


def _hair_directions(vertices, triangles, uv, bounds):
    """Return the longitudinal fiber axis for each native hair triangle."""
    if bounds is None:
        return None
    hair = np.all(bounds == [.5, .25, .75, .5], axis=1)
    if not hair.any():
        return None
    p = vertices[triangles[hair]]
    chart = uv[hair]
    # On the cap use the derivative along V at fixed U. A tapered tube
    # has constant U, so its longitudinal edges come from V differences.
    du = chart[:, 1:, 0] - chart[:, :1, 0]
    edge = p[:, 1:] - p[:, :1]
    axis = edge[:, 1]*du[:, :1] - edge[:, 0]*du[:, 1:]
    tube = np.all(du == 0., axis=1)
    height = chart[tube, :, 1]
    axis[tube] = np.einsum("ij,ijk->ik", height-height.mean(axis=1, keepdims=True), p[tube])
    directions = np.zeros((len(triangles), 3), dtype=np.float32)
    directions[hair] = axis/np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-10)
    return directions


def _hair_light(specular, axes, normal, roughness, lighting):
    """Approximate cylindrical reflection along the swept strands and scalp."""
    use = np.any(axes, axis=1)
    if not use.any():
        return
    fiber = axes[use]
    key, fill, key_power, fill_power, _ = _LIGHTING[lighting]
    sheen = np.zeros(len(fiber))
    for light, power in ((key, key_power), (fill, fill_power)):
        light = np.asarray(light)/np.linalg.norm(light)
        half = light + [0., 0., 1.]
        half /= np.linalg.norm(half)
        spread = .045+.23*roughness[use]
        grazing = np.exp(-.5*((fiber @ half)/spread)**2)
        facing = np.clip(normal[use] @ light, 0, 1)
        sheen += power*grazing*(.22+.78*facing)
    # Keep a small part of the surface gloss to break up the highlight.
    specular[use] = .28*specular[use] + sheen[:, None]*[.064, .058, .052]


# Camera-space directions and relative intensities. These are deliberately
# fixed so a material can be compared across the three lighting conditions.
_LIGHTING = {
    "portrait": ((.66, .49, .57), (-.71, .23, .49), 1.02, .135, .135),
    "studio": ((.45, .55, .7), (-.6, .25, .5), .53, .19, .33),
    "sun": ((.7, .38, .64), (-.5, .25, .3), .88, .08, .18),
    "grazing": ((.98, .12, .16), (-.4, .22, .55), .82, .12, .22),
}


def _corneal_light(norm, rough, lighting):
    """Camera-space softbox and fill reflections on the modeled corneal dome."""
    key, fill, _, _, _ = _LIGHTING[lighting]
    reflection = 2 * norm[:, 2, None] * norm - [0., 0., 1.]
    gloss = np.zeros(len(norm))
    for i, light in enumerate((key, fill)):
        direction = np.asarray(light) / np.linalg.norm(light)
        side = np.cross([0., 1., 0.], direction)
        side /= np.linalg.norm(side)
        up = np.cross(direction, side)
        u, v = reflection @ side, reflection @ up
        if lighting == "sun" and i == 0:
            spot = 1.9*np.exp(-(u*u + v*v) / .0035)
        elif lighting == "portrait" and i == 0:
            spot = 1.45*np.exp(-((u/.158)**4 + (v/.115)**4))
        else:
            spot = np.exp(-((u/.105)**4 + (v/.069)**4))
        # Preserve a subtle broader wet sheen below the sharp highlight.
        halo = .075 * np.exp(-(u*u + v*v) / .09)
        gloss += (spot + halo) * (reflection @ direction > 0) * (.92 if not i else .18)
    return gloss + .09 * np.clip((.08-rough) / .06, 0, 1) * np.maximum(norm[:, 2], 0)**3


def _shade_components(color, norm, rough, metal, skin=None, lighting="studio"):
    """Return linear-light diffuse and specular from the visible surface.

    The specular BRDF uses isotropic GGX with Smith masking and Schlick
    Fresnel. The additive skin wrap and a small backlit rim approximate
    scattering and fine facial hair; they do not model hair geometry or
    subsurface light transport.
    """
    if lighting not in _LIGHTING:
        raise ValueError(f"Unknown lighting preset: {lighting}")
    key, fill, key_power, fill_power, ambient = _LIGHTING[lighting]
    key = np.asarray(key, dtype=float); key /= np.linalg.norm(key)
    fill = np.asarray(fill, dtype=float); fill /= np.linalg.norm(fill)
    overhead = np.array([-.08, .92, .38]); overhead /= np.linalg.norm(overhead)
    color = np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055) ** 2.4)
    key_dot, fill_dot = norm @ key, norm @ fill
    diffuse_factor = (ambient + key_power*np.maximum(key_dot, 0)
                      + fill_power*np.maximum(fill_dot, 0)
                      + .08*np.maximum(norm @ overhead, 0))
    diffuse = color * (1-metal[:, None]) * diffuse_factor[:, None]
    if lighting == "portrait":
        # A cool strip behind the far shoulder separates the silhouette.
        # Only normals facing the strip receive its light.
        edge = np.maximum(norm @ [-.81, .46, -.36], 0)**2
        diffuse += color * (1-metal[:, None]) * edge[:, None] * [.52, .65, .84]
    if skin is not None and np.any(skin):
        wrap = np.maximum((key_dot + .24) / 1.24, 0) - np.maximum(key_dot, 0)
        diffuse[skin] += color[skin] * .25 * wrap[skin, None] * [1., .62, .45]
    # The incident flux is scaled for the existing renderer's broad area
    # lights. The roughness floor prevents singular highlights on poor inputs.
    alpha = np.maximum(np.clip(rough, 0, 1)**2, .035)
    ndv = np.maximum(norm[:, 2], 1e-4)
    f0 = .04*(1-metal[:, None])+color*metal[:, None]
    specular = np.zeros_like(color)
    for light, intensity in ((key, key_power), (fill, fill_power)):
        ndl = np.maximum(norm @ light, 0)
        half = light + [0., 0., 1.]
        half /= np.linalg.norm(half)
        ndh = np.maximum(norm @ half, 0)
        vdh = max(float(half[2]), 0)
        a2 = alpha*alpha
        distribution = a2/(np.pi * np.maximum((ndh*ndh*(a2-1)+1)**2, 1e-8))
        gv = 2*ndv/(ndv+np.sqrt(a2+(1-a2)*ndv*ndv))
        gl = 2*ndl/(ndl+np.sqrt(a2+(1-a2)*ndl*ndl)+1e-8)
        fresnel = f0+(1-f0)*(1-vdh)**5
        specular += (intensity*distribution*gv*gl/(4*ndv+1e-6))[:, None]*fresnel
    if skin is None or not np.all(skin):
        # Preserve the original material response on non-skin atlas charts.
        # This keeps fabric, hair and metal independent of the skin BRDF.
        half_key = key + [0., 0., 1.]; half_key /= np.linalg.norm(half_key)
        half_fill = fill + [0., 0., 1.]; half_fill /= np.linalg.norm(half_fill)
        exponent = 4 + 80 * (1 - np.clip(rough, 0, 1))**2
        legacy = (key_power/.53*.65*np.maximum(norm @ half_key, 0)**exponent
                  + fill_power/.19*.20*np.maximum(norm @ half_fill, 0)**exponent)
        if skin is None:
            specular = f0*legacy[:, None]
        else:
            specular[~skin] = f0[~skin]*legacy[~skin, None]
    if lighting == "portrait":
        specular += edge[:, None] * f0 * [.65, .85, 1.1]
    if skin is not None and np.any(skin):
        # A grazing rim suggests very fine vellus hair. The tint is purposely
        # subdued and only affects marked skin, never neighboring garments.
        rim = (1-np.clip(ndv,0,1))**4 * np.maximum(key_dot+.15,0)
        specular[skin] += .018*rim[skin,None]*[1., .72, .53]
    return diffuse, specular


def _shade_surface(color, norm, rough, metal, skin=None, lighting="studio"):
    """Shade a surface for callers that do not need separated light."""
    diffuse, specular = _shade_components(color, norm, rough, metal, skin, lighting)
    return np.clip(diffuse + specular, 0, 1)


# Variance in mm² and RGB weights from d'Eon & Luebke, GPU Gems 3,
# chapter 14, figure 14-13. Each channel integrates to one. This is a
# generic profile, not a measurement of the subject's optical properties.
_SKIN_PROFILE = (
    (.0064, (.233, .455, .649)),
    (.0484, (.100, .336, .344)),
    (.187,  (.118, .198, .000)),
    (.567,  (.113, .007, .007)),
    (1.99,  (.358, .004, .000)),
    (7.41,  (.078, .000, .000)),
)


def _diffusion_taps(sigma):
    """Group a discrete Gaussian into at most six distances per side."""
    radii = np.arange(1, max(1, round(3*sigma))+1)
    weights = np.exp(-.5*(radii/sigma)**2)
    weights /= 1 + 2*weights.sum()
    for group in np.array_split(np.arange(len(radii)), min(6, len(radii))):
        mass = weights[group].sum()
        yield round(float(weights[group] @ radii[group] / mass)), float(mass)


def _scatter_axis(light, runs, taps, axis):
    """Exchange equal energy in each direction along continuous strips of skin."""
    light = np.swapaxes(light, 0, axis)
    runs = np.swapaxes(runs, 0, axis)
    output = light.copy(order="K")
    for distance, weight in taps:
        transfer = light[distance:] - light[:-distance]
        transfer *= weight
        transfer[runs[distance:] != runs[:-distance]] = 0
        output[:-distance] += transfer
        output[distance:] -= transfer
    return np.swapaxes(output, 0, axis)


def _diffuse_skin(result, skin_mask, depth, pixels_per_meter, strength, *, linear=False):
    """Approximate multilayer diffusion on visible skin, before adding gloss.

    A shallow pass feeds a deeper, red-weighted pass. Each layer exchanges
    energy only within continuous regions. A run ends at any material gap or depth jump,
    so even the widest lobe cannot skip across an eye or a silhouette.
    """
    if not np.any(skin_mask) or strength <= 0:
        return
    y, x = np.nonzero(skin_mask)
    area = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    mask = skin_mask[area]
    rgb = result[area]
    color = rgb.copy() if linear else np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    z = depth[area]
    runs = []
    for axis in (0, 1):
        breaks = ~mask
        # Always break on both sides of a non-skin pixel. Limit depth
        # change to 1.5 mm or a steep continuous slope at low resolution.
        gap = np.abs(np.diff(z, axis=axis)) > max(.0015, 3/max(pixels_per_meter, 1))
        if axis == 0:
            breaks[1:] |= ~mask[:-1] | gap
        else:
            breaks[:, 1:] |= ~mask[:, :-1] | gap
        runs.append(np.cumsum(breaks, axis=axis, dtype=np.int32))
    # Split the fitted lobe weights into superficial and deep paths.
    # Light returning from the deeper layer traverses the superficial
    # layer too. Normalize the superficial mix per channel so that a
    # uniform field and the energy in a pin light are both preserved.
    shallow = _SKIN_PROFILE[:3]
    fraction = np.sum([weight for _, weight in shallow], axis=0).astype(color.dtype)
    outer = color.copy()
    for variance, amount in shallow:
        sigma = np.sqrt(variance)*pixels_per_meter*.001
        if sigma >= .42:
            taps = list(_diffusion_taps(min(sigma, 48.)))
            scattered = _scatter_axis(color, runs[1], taps, 1)
            scattered = _scatter_axis(scattered, runs[0], taps, 0)
            outer += (np.asarray(amount, dtype=color.dtype)/fraction)*(scattered-color)
    color += strength*(outer-color)
    for variance, amount in _SKIN_PROFILE[3:]:
        sigma = np.sqrt(variance)*pixels_per_meter*.001
        if sigma >= .42:
            taps = list(_diffusion_taps(min(sigma, 48.)))
            scattered = _scatter_axis(outer, runs[1], taps, 1)
            scattered = _scatter_axis(scattered, runs[0], taps, 0)
            color += (np.asarray(amount, dtype=color.dtype)*strength)*(scattered-outer)
    result[area][mask] = color[mask] if linear else np.where(
        color[mask] <= .0031308, color[mask]*12.92, 1.055*color[mask]**(1/2.4)-.055)


def _directional_occlusion(camera_depth, mask, span, pixels_per_span,
                           direction=(.63, .77), slope=.98):
    """Estimate soft key-light occlusion from the visible camera depth buffer.

    The light points up and to the right in camera coordinates. Only nearby
    depth samples can cast this short-range screen-space shadow. Hidden
    occluders and off-screen geometry are unavailable to this approximation.
    """
    height, width = mask.shape
    occlusion = np.zeros_like(camera_depth)
    for distance in (3, 6, 10, 16, 24):
        distance = max(1, round(distance * height / 960))
        dx = round(distance * direction[0])
        dy = -round(distance * direction[1])
        y0, y1 = max(0, -dy), min(height, height-dy)
        x0, x1 = max(0, -dx), min(width, width-dx)
        if y0 >= y1 or x0 >= x1:
            continue
        here = np.s_[y0:y1, x0:x1]
        neighbor = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        # A point on the ray toward the light becomes closer to the camera.
        ray_depth = distance * span / max(pixels_per_span, 1e-8) * slope
        delta = camera_depth[here] - camera_depth[neighbor]
        valid = mask[here] & mask[neighbor] & (delta < span * .075)
        strength = np.clip((delta - ray_depth - .001 * span) / (.008 * span), 0, 1)
        occlusion[here] = np.maximum(occlusion[here], np.where(valid, strength, 0))
    # Blur with mask normalization to avoid bleeding into the background.
    sigma = max(.75, height / 960 * 1.3)
    density = gaussian_filter(mask.astype(np.float32), sigma)
    return gaussian_filter(occlusion, sigma) / np.maximum(density, .05)


def _skin_occlusion(depth, visible, skin, pixels_per_meter):
    """Estimate local concavity at two portrait scales in camera space.

    Paired samples cancel a planar slope. Reject hidden or distant surfaces
    so a silhouette cannot cast a stripe across unrelated skin.
    """
    y, x = np.nonzero(skin)
    occlusion = np.zeros_like(depth, dtype=np.float32)
    if not y.size:
        return occlusion
    center = depth[y, x]
    for radius, weight in ((.003, .46), (.011, .54)):
        distance = max(1, round(radius*pixels_per_meter))
        diagonal = max(1, round(.707*distance))
        for dy, dx in ((distance, 0), (0, distance), (diagonal, diagonal), (diagonal, -diagonal)):
            keep = ((y >= dy) & (y < depth.shape[0]-dy)
                    & (x >= abs(dx)) & (x < depth.shape[1]-abs(dx)))
            a, b = y[keep], x[keep]
            p = (a+dy, b+dx)
            q = (a-dy, b-dx)
            left, right = center[keep]-depth[p], center[keep]-depth[q]
            valid = visible[p] & visible[q] & (np.maximum(abs(left), abs(right)) < 3*radius)
            strength = np.clip((left+right)/radius - .05, 0., 1.)
            occlusion[a, b] += .25*weight*strength*valid
    return gaussian_filter(occlusion, np.clip(.0007*pixels_per_meter, .6, 6.))


def _lid_contact(diffuse, specular, eyes, pixels_per_meter):
    """Approximate eyelid shadows and the lower tear line on visible eye pixels."""
    y, x = np.nonzero(eyes)
    if not y.size:
        return
    area = np.s_[max(0, y.min()-1):y.max()+2, max(0, x.min()-1):x.max()+2]
    visible = eyes[area]
    aperture = visible.astype(np.float32)
    # The vertical derivative distinguishes the upper lid from the lower one.
    # Use metric distances to keep shadows consistent when the camera zooms.
    radius = float(np.clip(.0021*pixels_per_meter, 1., 48.))
    coverage = gaussian_filter(aperture, radius, mode="constant")
    slope = gaussian_filter(aperture, radius, order=(1, 0), mode="constant") * radius
    shade = np.clip(.93*(1-coverage) + .62*slope, 0., .75)
    diffuse[area][visible] *= 1 - shade[visible, None]*[.88, 1., 1.]
    specular[area][visible] *= 1 - shade[visible, None]*.7
    width = float(np.clip(.00016*pixels_per_meter, .6, 4.))
    edge = gaussian_filter(aperture, width, order=(1, 0), mode="constant") * width
    wet = np.maximum(-edge, 0.) * np.clip(-3*slope, 0., 1.)
    # The narrow seam beneath the lid receives less incident light than
    # the rest of the sclera. Fade the tear highlight at the canthi.
    distance = distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1]
    contact = np.exp(-distance/max(.00038*pixels_per_meter, .8))
    diffuse[area][visible] *= 1-contact[visible, None]*[.25, .48, .51]
    specular[area][visible] += (.38*wet*np.clip(2*coverage, 0, 1))[visible, None]


def render(meshes, base_rgb, yaw, resolution, albedo=None, portrait=False, _portrait_sampled=False,
           *, lighting="studio", closeup=False, framing_vertices=None):
    if lighting not in _LIGHTING:
        raise ValueError(f"Unknown lighting preset: {lighting}")
    if closeup and not portrait:
        raise ValueError("A close-up requires portrait=True.")
    if closeup not in (False, True, "mouth"):
        raise ValueError("Choose a facial close-up or mouth detail.")
    (w, h) = resolution
    if portrait and not _portrait_sampled:
        # Resolve subpixel hair strands on close-ups without multiplying the
        # cost of the four full-body views.
        samples = 2 if closeup else 1.5
        size = (max(1, round(w * samples)), max(1, round(h * samples)))
        high = render(meshes, base_rgb, yaw, size, albedo, portrait=True, _portrait_sampled=True,
                      lighting=lighting, closeup=closeup, framing_vertices=framing_vertices)
        return high.resize((w, h), Image.Resampling.LANCZOS)
    a = np.deg2rad(yaw)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    # Keep a fixed camera across a clip by supplying the same reference each frame.
    primary = np.asarray(meshes[0].vertices if framing_vertices is None else framing_vertices) @ rot.T
    (lo, hi) = (primary.min(axis=0), primary.max(axis=0))
    span = max(0.0001, hi[1] - lo[1])
    center = (lo + hi) * 0.5
    dist = span * 2.4
    focal = h * 0.84 * dist / span
    if not portrait:
        # Keep every rotated vertex visible, including wide T-poses and shallow
        # aspect ratios. Perspective makes the nearest vertex the limiting one.
        inv_depth = 1 / np.maximum(.25, dist-primary[:, 2])
        horizontal = np.max(np.abs(primary[:, 0] - center[0]) * inv_depth)
        vertical = np.max(np.abs(primary[:, 1] - center[1]) * inv_depth)
        focal = min(focal, .46*w/max(horizontal, 1e-8), .46*h/max(vertical, 1e-8))
    if portrait:
        center[1] = lo[1] + span * 0.9
        focal *= 3.7 * (8 if closeup else 1)
    (yy, xx) = np.mgrid[:h, :w]
    bg = 0.52 + 0.1 * (1 - yy / max(1, h - 1))
    if lighting == "portrait":
        # A softly lit sweep behind the shoulders. Only uncovered pixels
        # receive the backdrop, keeping the color of the asset independent.
        radius = ((xx/w-.37)/.76)**2 + ((yy/h-.46)/.78)**2
        bg = .16 + .29*np.exp(-radius*1.7)
        result = np.stack([bg*.86, bg*.95, bg], axis=-1)
    else:
        result = np.stack([bg * 0.98, bg * 0.99, bg], axis=-1)
    background = result.copy()
    depth = np.full((h, w), -np.inf)
    diffuse_buffer = np.zeros((h, w, 3), dtype=np.float32)
    specular_buffer = np.zeros_like(diffuse_buffer)
    skin_mask = np.zeros((h, w), dtype=bool) if portrait else None
    eye_mask = np.zeros((h, w), dtype=bool) if portrait else None
    for (mesh_index, mesh) in enumerate(meshes):
        v = np.asarray(mesh.vertices) @ rot.T
        n = np.asarray(mesh.vertex_normals) @ rot.T
        faces = np.asarray(mesh.faces)
        valid = (np.asarray(mesh.face_normals) @ rot.T)[:, 2] > -0.1
        faces = faces[valid]
        if not len(faces):
            continue
        dz = np.maximum(0.25, dist - v[:, 2])
        inv = 1 / dz
        xy = np.column_stack(((v[:, 0] - center[0]) * focal * inv + w * 0.5, h * 0.5 - (v[:, 1] - center[1]) * focal * inv))
        if closeup:
            offset = (0., -5.) if closeup == "mouth" else (64., 75.)
            xy += np.array(offset) * 4 * h / 640
        tri = xy[faces]
        lower = np.floor(tri.min(axis=1)).astype(int)
        upper = np.ceil(tri.max(axis=1)).astype(int)
        # Most of the character lies outside a portrait. Exclude those
        # triangles once before testing the remaining bounds in every tile.
        inside = (lower[:, 0] < w) & (upper[:, 0] >= 0) & (lower[:, 1] < h) & (upper[:, 1] >= 0)
        if not np.any(inside):
            continue
        faces, tri, lower, upper = faces[inside], tri[inside], lower[inside], upper[inside]
        uv = getattr(mesh.visual, 'uv', None)
        material = getattr(mesh.visual, 'material', None)
        if uv is not None and len(uv) == len(v):
            face_uv = np.asarray(uv)[faces]
            face_bounds = None if mesh.metadata.get("face_material") else _chart_bounds(mesh, face_uv)
        else:
            face_uv, face_bounds = None, None
        fiber_axes = _hair_directions(v, faces, face_uv, face_bounds)
        color_map = albedo if mesh_index == 0 and albedo is not None else getattr(material, 'baseColorTexture', None)
        normal_map = getattr(material, 'normalTexture', None)
        mr_map = getattr(material, 'metallicRoughnessTexture', None)
        (color_map, normal_map, mr_map) = (_mipmaps(image) for image in (color_map, normal_map, mr_map))
        metal_factor = getattr(material, 'metallicFactor', None)
        metal_factor = float(metal_factor) if metal_factor is not None else 0.0
        rough_factor = getattr(material, 'roughnessFactor', None)
        rough_factor = float(rough_factor) if rough_factor is not None else 0.55
        for top in range(0, h, 16):
            for left in range(0, w, 16):
                bottom = min(h, top + 16)
                right = min(w, left + 16)
                candidates = np.flatnonzero((lower[:, 0] < right) & (upper[:, 0] >= left) & (lower[:, 1] < bottom) & (upper[:, 1] >= top))
                if not len(candidates):
                    continue
                (gy, gx) = np.mgrid[top:bottom, left:right]
                x = gx.ravel()[None, :]
                y = gy.ravel()[None, :]
                best = depth[top:bottom, left:right].ravel().copy()
                bestface = np.full(best.shape, -1, dtype=int)
                bestw = np.zeros((len(best), 3))
                for start in range(0, len(candidates), 128):
                    ids = candidates[start:start + 128]
                    t = tri[ids]
                    (x0, y0) = (t[:, 0, 0, None], t[:, 0, 1, None])
                    (x1, y1) = (t[:, 1, 0, None], t[:, 1, 1, None])
                    (x2, y2) = (t[:, 2, 0, None], t[:, 2, 1, None])
                    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                    den = np.where(np.abs(den) < 1e-09, np.nan, den)
                    b0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
                    b1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
                    b2 = 1 - b0 - b1
                    invz = inv[faces[ids]]
                    z = b0 * invz[:, 0, None] + b1 * invz[:, 1, None] + b2 * invz[:, 2, None]
                    z = np.where((b0 >= -0.0001) & (b1 >= -0.0001) & (b2 >= -0.0001), z, -np.inf)
                    choice = np.argmax(z, axis=0)
                    values = z[choice, np.arange(z.shape[1])]
                    take = values > best
                    best[take] = values[take]
                    bestface[take] = ids[choice[take]]
                    weights = np.stack((b0[choice, np.arange(z.shape[1])], b1[choice, np.arange(z.shape[1])], b2[choice, np.arange(z.shape[1])]), axis=1)
                    bestw[take] = weights[take]
                hit = bestface >= 0
                if not np.any(hit):
                    continue
                ids = bestface[hit]
                f = faces[ids]
                weights = bestw[hit] * inv[f]
                weights /= weights.sum(axis=1, keepdims=True)
                norm = np.einsum('ij,ijk->ik', weights, n[f])
                norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-08)
                uv_triangles = face_uv[ids] if face_uv is not None else None
                coords = np.einsum('ij,ijk->ik', weights, uv_triangles) if uv_triangles is not None else None
                bounds = face_bounds[ids] if face_bounds is not None else None
                if coords is not None:
                    screen_triangles = xy[f]
                    uv_edges = uv_triangles[:, 1:] - uv_triangles[:, :1]
                    screen_edges = screen_triangles[:, 1:] - screen_triangles[:, :1]
                    # Largest UV gradient gives a conservative footprint for stretched triangles.
                    det = screen_edges[:, 0, 0] * screen_edges[:, 1, 1] - screen_edges[:, 0, 1] * screen_edges[:, 1, 0]
                    safe_det = np.where(np.abs(det) < 1e-8, 1e-8, det)
                    du_dx = (uv_edges[:, 0] * screen_edges[:, 1, 1, None] - uv_edges[:, 1] * screen_edges[:, 0, 1, None]) / safe_det[:, None]
                    du_dy = (uv_edges[:, 1] * screen_edges[:, 0, 0, None] - uv_edges[:, 0] * screen_edges[:, 1, 0, None]) / safe_det[:, None]
                    footprint = np.maximum(np.linalg.norm(du_dx, axis=1), np.linalg.norm(du_dy, axis=1))
                color = _sample(color_map, coords, footprint, bounds) if coords is not None and color_map is not None else np.broadcast_to(np.asarray(base_rgb) / 255.0, (len(f), 3))
                rough = np.full(len(f), rough_factor)
                metal = np.full(len(f), metal_factor)
                if coords is not None and mr_map is not None:
                    mr = _sample(mr_map, coords, footprint, bounds)
                    rough *= mr[:, 1]
                    metal *= mr[:, 2]
                if coords is not None and normal_map is not None:
                    # glTF stores texture v downward while trimesh UVs use v upward.
                    # Use the exported orientation for the tangent basis.
                    uvtri = uv_triangles.copy()
                    uvtri[:, :, 1] *= -1
                    d1 = uvtri[:, 1] - uvtri[:, 0]
                    d2 = uvtri[:, 2] - uvtri[:, 0]
                    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
                    tangent = (v[f[:, 1]] - v[f[:, 0]]) * d2[:, 1, None] - (v[f[:, 2]] - v[f[:, 0]]) * d1[:, 1, None]
                    tangent *= np.where(det < 0, -1.0, 1.0)[:, None]
                    tangent -= norm * np.sum(tangent * norm, axis=1, keepdims=True)
                    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-08)
                    bitangent = np.cross(norm, tangent) * np.where(det < 0, -1.0, 1.0)[:, None]
                    m = _sample(normal_map, coords, footprint, bounds) * 2 - 1
                    norm = tangent * m[:, 0, None] + bitangent * m[:, 1, None] + norm * m[:, 2, None]
                    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-08)
                skin = np.ones(len(f), dtype=bool) if mesh.metadata.get("face_material") else _skin_chart(bounds)
                if portrait:
                    surface = skin_mask[top:bottom, left:right]
                    surface[hit.reshape(surface.shape)] = False if skin is None else skin
                    eye_mask[top:bottom, left:right][hit.reshape(surface.shape)] = mesh_index == 1
                diffuse, specular = _shade_components(color, norm, rough, metal, skin, lighting)
                if fiber_axes is not None:
                    _hair_light(specular, fiber_axes[ids], norm, rough, lighting)
                if mesh_index == 1:
                    specular += _corneal_light(norm, rough, lighting)[:, None]
                for surface, light in ((diffuse_buffer, diffuse), (specular_buffer, specular)):
                    tile = surface[top:bottom, left:right].reshape(-1, 3).copy()
                    tile[hit] = light
                    surface[top:bottom, left:right] = tile.reshape(bottom - top, right - left, 3)
                depth[top:bottom, left:right] = best.reshape(bottom - top, right - left)
    mask = np.isfinite(depth)
    if np.any(mask):
        camera_depth = np.zeros_like(depth)
        camera_depth[mask] = 1.0 / depth[mask]
        occlusion = np.zeros_like(depth)
        counts = np.zeros_like(depth)
        for (dy, dx) in ((-3, 0), (3, 0), (0, -3), (0, 3), (-5, -5), (-5, 5), (5, -5), (5, 5)):
            (y0, y1) = (max(0, -dy), min(h, h - dy))
            (x0, x1) = (max(0, -dx), min(w, w - dx))
            here = np.s_[y0:y1, x0:x1]
            neighbor = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            valid = mask[here] & mask[neighbor]
            delta = camera_depth[here] - camera_depth[neighbor]
            contribution = np.clip((delta - span * 0.002) / (span * 0.04), 0, 1)
            contribution = np.where((delta < span * 0.1) & valid, contribution, 0)
            occlusion[here] += contribution
            counts[here] += valid
        occlusion = gaussian_filter(occlusion / np.maximum(counts, 1), sigma=1.0)
        diffuse_buffer[mask] *= 1.0 - 0.25 * occlusion[mask, None]
        specular_buffer[mask] *= 1.0 - 0.25 * occlusion[mask, None]
        key = np.asarray(_LIGHTING[lighting][0], dtype=float)
        projected = max(np.linalg.norm(key[:2]), 1e-8)
        direct_shadow = _directional_occlusion(camera_depth, mask, span, focal / dist * span,
                                               key[:2]/projected, key[2]/projected)
        shadow = (.48 if lighting == "portrait" else .20)*direct_shadow[mask, None]
        diffuse_buffer[mask] *= 1.0 - shadow
        specular_buffer[mask] *= 1.0 - shadow
        if portrait:
            _lid_contact(diffuse_buffer, specular_buffer, eye_mask, focal/dist)
            cavity = _skin_occlusion(camera_depth, mask, skin_mask, focal/dist)
            diffuse_buffer[skin_mask] *= 1 - cavity[skin_mask, None]*[.46, .54, .58]
            specular_buffer[skin_mask] *= 1 - cavity[skin_mask, None]*.65
            strength = meshes[0].metadata.get("subsurface_scattering", .7)
            _diffuse_skin(diffuse_buffer, skin_mask, camera_depth, focal/dist,
                          float(np.clip(strength, 0, 1)), linear=True)
        linear = np.clip(diffuse_buffer[mask] + specular_buffer[mask], 0, 1)
        result[mask] = np.where(linear <= .0031308, linear*12.92,
                                1.055*linear**(1/2.4)-.055)
    if np.any(mask) and (not portrait):
        (ys, xs) = np.nonzero(mask)
        bottom = int(ys.max())
        shadow = np.zeros((h, w), dtype=np.float32)
        feet = xs[ys >= bottom - max(2, h // 60)]
        if len(feet):
            shadow[min(h - 1, bottom + 1), feet] = 1.0
            shadow = gaussian_filter(shadow, sigma=(max(2, h / 90), max(3, w / 35)))
            if shadow.max() > 0:
                shadow /= shadow.max()
                background[~mask] *= 1 - 0.18 * shadow[~mask, None]
                result[~mask] = background[~mask]
    # Smooth the silhouette at pixel scale. Nearest interior colors prevent a
    # gray halo around thin fingers and garment edges.
    if np.any(mask) and not np.all(mask):
        coverage = gaussian_filter(mask.astype(np.float32), sigma=.55)
        edge = (coverage > .001) & (coverage < .999)
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        foreground = result[tuple(nearest)]
        result[edge] = (foreground[edge] * coverage[edge, None]
                        + background[edge] * (1-coverage[edge, None]))
    return Image.fromarray((np.clip(result, 0, 1) * 255).astype(np.uint8))

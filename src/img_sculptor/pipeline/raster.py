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


def _shade_surface(color, norm, rough, metal, skin=None):
    """Approximate broad studio illumination in linear light.

    A small wrapped diffuse contribution softens light falloff on native skin
    charts. This is a local scattering approximation, not volumetric transport.
    Unmarked meshes keep their supplied material behavior.
    """
    key = np.array([.45, .55, .7]); key /= np.linalg.norm(key)
    fill = np.array([-.6, .25, .5]); fill /= np.linalg.norm(fill)
    overhead = np.array([-.08, .92, .38]); overhead /= np.linalg.norm(overhead)
    view = np.array([0., 0., 1.])
    half_key = key + view; half_key /= np.linalg.norm(half_key)
    half_fill = fill + view; half_fill /= np.linalg.norm(half_fill)
    color = np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055) ** 2.4)
    key_dot = norm @ key
    fill_dot = norm @ fill
    diffuse = (.33 + .53*np.maximum(key_dot, 0) + .19*np.maximum(fill_dot, 0)
               + .08*np.maximum(norm @ overhead, 0))
    diffuse_rgb = np.broadcast_to(diffuse[:, None], color.shape).copy()
    if skin is not None and np.any(skin):
        # A little warm, spatially broad illumination is seen at the terminator.
        # Albedo is still preserved and no neighboring chart or background is blurred.
        wrap = np.maximum((key_dot + .24) / 1.24, 0) - np.maximum(key_dot, 0)
        diffuse_rgb[skin] += .25 * wrap[skin, None] * [1., .62, .45]
    exponent = 4 + 80 * (1 - np.clip(rough, 0, 1)) ** 2
    spec = (.65*np.maximum(norm @ half_key, 0)**exponent
            + .20*np.maximum(norm @ half_fill, 0)**exponent)
    f0 = .04 * (1 - metal[:, None]) + color * metal[:, None]
    return np.clip(color * (1 - metal[:, None]) * diffuse_rgb + f0 * spec[:, None], 0, 1)


def _diffuse_skin(result, skin_mask, depth, pixels_per_meter, strength):
    """Approximate short-range transport within visible skin in linear light.

    The two normalized kernels radiate over a wider radius for red. Limit
    blending near the silhouette and depth discontinuities to keep separate
    surfaces and the eyes out of the calculation.
    """
    if not np.any(skin_mask) or strength <= 0:
        return
    y, x = np.nonzero(skin_mask)
    area = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    mask = skin_mask[area]
    rgb = result[area]
    color = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    base = color.copy()
    z = depth[area]
    for radius, amount in ((.00065, [.23,.19,.15]), (.0021, [.24,.09,.04])):
        sigma = min(8., radius*pixels_per_meter)
        if sigma < .42:
            continue
        density = gaussian_filter(mask.astype(np.float32), sigma)
        local_z = gaussian_filter(np.where(mask, z, 0.), sigma) / np.maximum(density,.01)
        weight = strength * density * np.exp(-((z-local_z)/.002)**2)
        for channel, gain in enumerate(amount):
            diffuse = gaussian_filter(np.where(mask, base[:,:,channel], 0.), sigma)
            diffuse /= np.maximum(density, .01)
            color[:,:,channel] += gain*weight*(diffuse-base[:,:,channel])
    result[area][mask] = np.where(color[mask] <= .0031308, color[mask]*12.92,
                                  1.055*color[mask]**(1/2.4)-.055)


def _directional_occlusion(camera_depth, mask, span, pixels_per_span):
    """Estimate soft key-light occlusion from the visible camera depth buffer.

    The light points up and to the right in camera coordinates. Only nearby
    depth samples can cast this short-range screen-space shadow. Hidden
    occluders and off-screen geometry are unavailable to this approximation.
    """
    height, width = mask.shape
    occlusion = np.zeros_like(camera_depth)
    for distance in (3, 6, 10, 16, 24):
        distance = max(1, round(distance * height / 960))
        dx = max(1, round(distance * .63))
        dy = -max(1, round(distance * .77))
        y0, y1 = max(0, -dy), min(height, height-dy)
        x0, x1 = max(0, -dx), min(width, width-dx)
        if y0 >= y1 or x0 >= x1:
            continue
        here = np.s_[y0:y1, x0:x1]
        neighbor = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        # A point on the ray toward the light becomes closer to the camera.
        ray_depth = distance * span / max(pixels_per_span, 1e-8) * .98
        delta = camera_depth[here] - camera_depth[neighbor]
        valid = mask[here] & mask[neighbor] & (delta < span * .075)
        strength = np.clip((delta - ray_depth - .001 * span) / (.008 * span), 0, 1)
        occlusion[here] = np.maximum(occlusion[here], np.where(valid, strength, 0))
    # Blur with mask normalization to avoid bleeding into the background.
    sigma = max(.75, height / 960 * 1.3)
    density = gaussian_filter(mask.astype(np.float32), sigma)
    return gaussian_filter(occlusion, sigma) / np.maximum(density, .05)


def render(meshes, base_rgb, yaw, resolution, albedo=None, portrait=False, _portrait_sampled=False):
    (w, h) = resolution
    if portrait and not _portrait_sampled:
        # Resolve subpixel hair strands on close-ups without multiplying the
        # cost of the four full-body views.
        size = (max(1, round(w * 1.5)), max(1, round(h * 1.5)))
        high = render(meshes, base_rgb, yaw, size, albedo, portrait=True, _portrait_sampled=True)
        return high.resize((w, h), Image.Resampling.LANCZOS)
    a = np.deg2rad(yaw)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    primary = np.asarray(meshes[0].vertices) @ rot.T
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
        focal *= 3.7
    (yy, xx) = np.mgrid[:h, :w]
    bg = 0.52 + 0.1 * (1 - yy / max(1, h - 1))
    result = np.stack([bg * 0.98, bg * 0.99, bg], axis=-1)
    background = result.copy()
    depth = np.full((h, w), -np.inf)
    skin_mask = np.zeros((h, w), dtype=bool) if portrait else None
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
        tri = xy[faces]
        lower = np.floor(tri.min(axis=1)).astype(int)
        upper = np.ceil(tri.max(axis=1)).astype(int)
        uv = getattr(mesh.visual, 'uv', None)
        material = getattr(mesh.visual, 'material', None)
        if uv is not None and len(uv) == len(v):
            face_uv = np.asarray(uv)[faces]
            face_bounds = _chart_bounds(mesh, face_uv)
        else:
            face_uv, face_bounds = None, None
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
                skin = _skin_chart(bounds)
                if portrait:
                    surface = skin_mask[top:bottom, left:right]
                    surface[hit.reshape(surface.shape)] = False if skin is None else skin
                linear = _shade_surface(color, norm, rough, metal, skin)
                if mesh_index == 1:
                    # A narrow corneal reflection over the iris and sclera.
                    light_reflection = np.array([.185, .245, .952])
                    light_reflection /= np.linalg.norm(light_reflection)
                    reflection = np.maximum(norm @ light_reflection, 0)**420
                    linear = np.clip(linear + .84*reflection[:, None], 0, 1)
                shaded = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
                tile = result[top:bottom, left:right].reshape(-1, 3).copy()
                tile[hit] = shaded
                result[top:bottom, left:right] = tile.reshape(bottom - top, right - left, 3)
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
        result[mask] *= 1.0 - 0.25 * occlusion[mask, None]
        direct_shadow = _directional_occlusion(camera_depth, mask, span, focal / dist * span)
        result[mask] *= 1.0 - 0.20 * direct_shadow[mask, None]
        if portrait:
            strength = meshes[0].metadata.get("subsurface_scattering", .7)
            _diffuse_skin(result, skin_mask, camera_depth, focal/dist, float(np.clip(strength, 0, 1)))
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

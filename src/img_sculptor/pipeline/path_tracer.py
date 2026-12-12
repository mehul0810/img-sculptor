"""CPU path tracing for local material and geometry previews.

Uses area emitters and one indirect diffuse bounce. Skin receives a bounded
single-scattering path within its mesh and an additional screen-space
diffusion approximation. The eye uses a single-interface iris approximation.
This is not a full multi-scattering model of skin, bone or eyes.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from img_sculptor.pipeline.raster import _sample_level, _diffuse_skin


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class _BVH:
    def __init__(self, triangles, leaf_size=12):
        self.triangles = np.asarray(triangles, dtype=np.float32)
        self.lo = self.triangles.min(axis=1)
        self.hi = self.triangles.max(axis=1)
        self.center = .5*(self.lo+self.hi)
        self.nodes = []
        self.leaf_size = leaf_size
        self._build(np.arange(len(triangles), dtype=np.int32))

    def _build(self, ids):
        index = len(self.nodes)
        low, high = self.lo[ids].min(axis=0), self.hi[ids].max(axis=0)
        self.nodes.append(None)
        if len(ids) <= self.leaf_size:
            self.nodes[index] = (low, high, -1, -1, ids)
        else:
            axis = np.argmax(np.ptp(self.center[ids], axis=0))
            order = np.argpartition(self.center[ids, axis], len(ids)//2)
            left = self._build(ids[order[:len(ids)//2]])
            right = self._build(ids[order[len(ids)//2:]])
            self.nodes[index] = (low, high, left, right, None)
        return index

    def intersect(self, origin, direction, max_distance=None):
        origin, direction = np.asarray(origin), np.asarray(direction)
        count = len(origin)
        distance = (np.full(count, np.inf) if max_distance is None
                    else np.broadcast_to(max_distance, (count,)).astype(float).copy())
        tri_id = np.full(count, -1, dtype=np.int32)
        bary = np.zeros((count, 2), dtype=np.float32)
        inv = np.divide(1., direction, out=np.full_like(direction, 1e30), where=np.abs(direction)>1e-15)
        stack = [(0, np.arange(count, dtype=np.int32))]
        while stack:
            node, rays = stack.pop()
            if not len(rays):
                continue
            low, high, left, right, ids = self.nodes[node]
            a, b = (low-origin[rays])*inv[rays], (high-origin[rays])*inv[rays]
            near = np.maximum(np.minimum(a, b).max(axis=1), 1e-6)
            far = np.minimum(np.maximum(a, b).min(axis=1), distance[rays])
            rays = rays[far >= near]
            if not len(rays):
                continue
            if ids is None:
                stack.extend(((left, rays), (right, rays)))
                continue
            t = self.triangles[ids]
            e1, e2 = t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
            p = np.cross(direction[rays, None, :], e2[None, :, :])
            det = np.einsum('tj,rtj->rt', e1, p)
            safe = np.where(np.abs(det)>1e-10, det, 1.)
            s = origin[rays, None, :]-t[None, :, 0, :]
            u = np.einsum('rtj,rtj->rt', s, p)/safe
            q = np.cross(s, e1[None, :, :])
            v = np.einsum('rj,rtj->rt', direction[rays], q)/safe
            d = np.einsum('tj,rtj->rt', e2, q)/safe
            ok = (np.abs(det)>1e-10)&(u>=0)&(v>=0)&(u+v<=1)&(d>1e-6)&(d<distance[rays, None])
            candidates = np.where(ok, d, np.inf)
            nearest = np.argmin(candidates, axis=1)
            chosen = candidates[np.arange(len(rays)), nearest]
            take = np.isfinite(chosen)
            rr, tt = rays[take], nearest[take]
            distance[rr] = chosen[take]
            tri_id[rr] = ids[tt]
            bary[rr] = np.column_stack((u[take, tt], v[take, tt]))
        return distance, tri_id, bary


def _linear(rgb):
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def _srgb(rgb):
    rgb = np.maximum(rgb, 0.)
    return np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)


def _scene(meshes, rotation):
    triangles, normals, texcoords, materials, surface_ids = [], [], [], [], []
    for mesh in meshes:
        vertex = np.asarray(mesh.vertices) @ rotation.T
        faces = np.asarray(mesh.faces, dtype=np.int32)
        if not len(faces):
            continue
        triangles.append(vertex[faces])
        normals.append((np.asarray(mesh.vertex_normals) @ rotation.T)[faces])
        uv = getattr(mesh.visual, 'uv', None)
        texcoords.append(np.asarray(uv)[faces] if uv is not None and len(uv)==len(vertex)
                         else np.zeros((len(faces), 3, 2)))
        surface_ids.append(np.full(len(faces), len(materials), dtype=np.int16))
        material = getattr(mesh.visual, 'material', None)
        def image(name):
            value = getattr(material, name, None)
            return np.asarray(value.convert('RGB')) if value is not None else None
        def factor(name, default):
            value = getattr(material, name, None)
            return default if value is None else float(value)
        name = getattr(material, 'name', '') or ''
        kind = ('face' if name == 'facial_skin' or mesh.metadata.get('face_material') else
                'atlas' if mesh.metadata.get('surface_layout') else
                'eye' if name == 'human_eye_pbr' else 'other')
        materials.append((image('baseColorTexture'), image('normalTexture'),
                          image('metallicRoughnessTexture'), factor('roughnessFactor', .55),
                          factor('metallicFactor', 0.), kind))
    if not triangles:
        raise ValueError('At least one nonempty triangle mesh is required.')
    return tuple(np.concatenate(x).astype(np.float32) for x in (triangles, normals, texcoords)), np.concatenate(surface_ids), materials


def _refract(direction, normal, eta):
    """Snell transmission and Fresnel reflectance for a lossless interface."""
    cosine = np.clip(-np.sum(direction*normal, axis=1), 0., 1.)
    k = 1-eta*eta*(1-cosine*cosine)
    transmitted = eta*direction+(eta*cosine-np.sqrt(np.maximum(k, 0)))[:,None]*normal
    f0 = ((1-eta)/(1+eta))**2
    reflectance = f0+(1-f0)*(1-cosine)**5
    return _unit(transmitted), np.where(k < 0, 1., reflectance)


def _iris_coordinates(direction, normal, triangle, uv, coords):
    """Project a refracted ray to a shallow iris plane under the cornea.

    The triangle's UV gradient maps the lateral refracted travel to the eye
    chart. The 1.5 mm depth and refractive index are shared model priors.
    """
    transmitted, fresnel = _refract(direction, normal, 1/1.376)
    depth = .0015
    down = np.maximum(-np.sum(transmitted*normal, axis=1), .08)
    displacement = depth*(transmitted/down[:,None]+normal)
    e1, e2 = triangle[:,1]-triangle[:,0], triangle[:,2]-triangle[:,0]
    a = np.sum(e1*e1,axis=1); b = np.sum(e1*e2,axis=1); c = np.sum(e2*e2,axis=1)
    det = a*c-b*b
    u = np.sum(displacement*e1,axis=1); v = np.sum(displacement*e2,axis=1)
    inv = 1/np.maximum(det, 1e-15)
    delta = (u*c-v*b)[:,None]*inv[:,None]*(uv[:,1]-uv[:,0])
    delta += (v*a-u*b)[:,None]*inv[:,None]*(uv[:,2]-uv[:,0])
    # Only the cornea covers the iris. Fade through its edge into the sclera.
    radius = np.linalg.norm((coords-.5)*2,axis=1)
    blend = np.clip((.49-radius)/.08,0,1)
    blend *= (det > 1e-15)
    return np.clip(coords+delta*blend[:,None], .001, .999), fresnel*blend


def _is_skin(ids, bary, uv, surface_ids, materials):
    """Identify only explicitly marked face material and bundled skin charts."""
    result = np.zeros(len(ids), dtype=bool)
    valid = ids >= 0
    if not valid.any():
        return result
    selected = ids[valid]
    kinds = np.array([m[-1] for m in materials])[surface_ids[selected]]
    coords = np.einsum('ij,ijk->ik',
                       np.column_stack((1-bary[valid].sum(axis=1), bary[valid])),
                       uv[selected])
    chart = (((coords[:,0] < .5)&(coords[:,1] > .5)) |
             ((coords[:,0] > .75)&(coords[:,1] > .25)&(coords[:,1] < .5)))
    result[valid] = (kinds == 'face') | ((kinds == 'atlas') & chart)
    return result


def _scatter_skin(p, direction, normal, light_points, light_normal, light_area,
                  tree, triangles, uv, surface, materials, rng):
    """Sample one isotropic scattering event within the fitted skin boundary.

    The 1.25 mm mean free path and RGB absorption coefficients are generic
    priors. Paths terminate at another surface, a non-skin exit, or 4 cm.
    Illumination is traced from the sampled exit toward the area light. The
    returned contribution is a single-event estimate, not an anatomical
    multilayer model. All distances and extinction coefficients use metres.
    """
    count = len(p)
    result = np.zeros((count, 3))
    if not count:
        return result
    epsilon = 2e-6
    inside, fresnel_in = _refract(direction, normal, 1/1.4)
    mean_free_path = .00125
    depth = rng.exponential(mean_free_path, count)
    start = p + epsilon*inside
    _, before, _ = tree.intersect(start, inside, np.maximum(depth-epsilon, 0))
    candidates = np.flatnonzero(before < 0)
    if not len(candidates):
        return result
    point = p[candidates] + depth[candidates, None]*inside[candidates]
    z = rng.uniform(-1, 1, len(candidates))
    phi = rng.uniform(0, 2*np.pi, len(candidates))
    radius = np.sqrt(np.maximum(0., 1-z*z))
    travel = np.column_stack((radius*np.cos(phi), radius*np.sin(phi), z))
    distance, hit, bary = tree.intersect(point, travel, .04)
    valid = _is_skin(hit, bary, uv, surface, materials)
    if not valid.any():
        return result
    candidates, point, travel = candidates[valid], point[valid], travel[valid]
    distance, hit = distance[valid], hit[valid]
    tri = triangles[hit]
    exit_normal = _unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
    # A closed, consistently oriented surface must be crossed from inside.
    front = np.sum(exit_normal*travel,axis=1) > 0
    if not front.any():
        return result
    candidates, point, travel = candidates[front], point[front], travel[front]
    distance, exit_normal = distance[front], exit_normal[front]
    # Paths above the critical angle remain inside and do not reach the
    # external light in this single-event approximation.
    _, fresnel_out = _refract(travel, -exit_normal, 1.4)
    exit_point = point + travel*distance[:,None]
    delta = light_points[candidates] - exit_point
    light_distance = np.linalg.norm(delta, axis=1)
    light = delta / np.maximum(light_distance[:,None], 1e-10)
    light_cosine = np.maximum(np.sum(exit_normal*light,axis=1), 0.)
    emit_cosine = np.maximum(-light@light_normal, 0.)
    _, shadow, _ = tree.intersect(exit_point+epsilon*exit_normal, light,
                                  np.maximum(light_distance-epsilon, 0))
    flux = 9.0*light_area*light_cosine*emit_cosine/np.maximum(light_distance**2,1e-8)
    flux[shadow >= 0] = 0.
    path = depth[candidates] + distance
    # The exponential draw accounts for scattering on entry. To reach the
    # exit after just one event the outgoing leg must remain unscattered.
    transmittance = np.exp(-path[:, None]*np.array([45., 110., 190.])
                           - distance[:, None]/mean_free_path)
    result[candidates] = (((1-fresnel_in[candidates])*(1-fresnel_out)*flux)[:,None]
                          * transmittance / np.pi)
    return result


def _material(ids, bary, triangles, normals, uv, surface_ids, materials, default, directions=None):
    w = np.column_stack((1-bary.sum(axis=1), bary))
    normal = _unit(np.einsum('ij,ijk->ik', w, normals[ids]))
    coords = np.einsum('ij,ijk->ik', w, uv[ids])
    color = np.broadcast_to(np.asarray(default)/255., (len(ids), 3)).copy()
    rough, metal = np.full(len(ids), .55), np.zeros(len(ids))
    for index, (albedo, normal_map, mr, rf, mf, kind) in enumerate(materials):
        mask = surface_ids[ids] == index
        if not np.any(mask):
            continue
        if albedo is not None:
            chart = coords[mask]
            fresnel = 0.
            if kind == 'eye' and directions is not None:
                n = normal[mask]
                n = np.where((np.sum(n*directions[mask],axis=1)>0)[:,None], -n, n)
                chart, fresnel = _iris_coordinates(directions[mask], n, triangles[ids[mask]], uv[ids[mask]], chart)
            color[mask] = _sample_level(albedo, chart)*(1-np.asarray(fresnel)[...,None])
        rough[mask], metal[mask] = rf, mf
        if mr is not None:
            mapped = _sample_level(mr, coords[mask])
            rough[mask] *= mapped[:, 1]
            metal[mask] *= mapped[:, 2]
        if normal_map is not None:
            f = triangles[ids[mask]]
            chart = uv[ids[mask]].copy()
            chart[:, :, 1] *= -1
            d1, d2 = chart[:, 1]-chart[:, 0], chart[:, 2]-chart[:, 0]
            det = d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0]
            tangent = (f[:, 1]-f[:, 0])*d2[:, 1, None]-(f[:, 2]-f[:, 0])*d1[:, 1, None]
            tangent *= np.where(det<0, -1., 1.)[:, None]
            n = normal[mask]
            tangent = _unit(tangent-n*np.sum(tangent*n, axis=1, keepdims=True))
            bitangent = np.cross(n, tangent)*np.where(det<0, -1., 1.)[:, None]
            mapped = _sample_level(normal_map, coords[mask])*2-1
            mapped = tangent*mapped[:, 0, None]+bitangent*mapped[:, 1, None]+n*mapped[:, 2, None]
            normal[mask] = np.where((np.abs(det)>1e-10)[:, None], _unit(mapped), n)
    return _linear(np.clip(color, 0, 1)), normal, np.clip(rough,.06,1), np.clip(metal,0,1)


def _brdf(color, normal, view, light, rough, metal):
    ndl = np.maximum(np.sum(normal*light, axis=1), 0)
    ndv = np.maximum(np.sum(normal*view, axis=1), 1e-5)
    half = _unit(light+view)
    ndh = np.maximum(np.sum(normal*half, axis=1), 0)
    vdh = np.maximum(np.sum(view*half, axis=1), 0)
    alpha2 = np.maximum(rough**4, .001)
    distribution = alpha2/(np.pi*np.maximum((ndh**2*(alpha2-1)+1)**2, 1e-9))
    gv = 2*ndv/(ndv+np.sqrt(alpha2+(1-alpha2)*ndv**2))
    gl = 2*ndl/(ndl+np.sqrt(alpha2+(1-alpha2)*ndl**2)+1e-9)
    f0 = .04*(1-metal[:, None])+color*metal[:, None]
    fresnel = f0+(1-f0)*(1-vdh[:, None])**5
    specular = distribution[:, None]*gv[:, None]*gl[:, None]*fresnel/(4*ndv*ndl+1e-8)[:, None]
    diffuse = color*(1-metal[:, None])*(1-fresnel)/np.pi
    return diffuse*ndl[:, None], specular*ndl[:, None]


def _denoise_diffuse(irradiance, albedo, normal, depth, count):
    """Filter illumination within similar visible surfaces, preserving texture."""
    h,w = count.shape
    valid = count > 0
    denom = np.maximum(count, 1)[...,None]
    albedo = albedo/denom
    normal = _unit(normal/denom)
    depth = depth/np.maximum(count, 1)
    illumination = irradiance/np.maximum(albedo, .02)
    result = np.zeros_like(illumination)
    total = np.zeros((h,w), dtype=float)
    # The guide rejects normal and depth discontinuities and unlike albedo.
    for dy in range(-2,3):
        for dx in range(-2,3):
            y0,y1 = max(0,-dy),min(h,h-dy)
            x0,x1 = max(0,-dx),min(w,w-dx)
            here = np.s_[y0:y1,x0:x1]
            other = np.s_[y0+dy:y1+dy,x0+dx:x1+dx]
            dot = np.maximum(np.sum(normal[here]*normal[other],axis=2),0)
            dz = abs(depth[here]-depth[other])
            dc = np.sum((albedo[here]-albedo[other])**2,axis=2)
            weight = np.exp(-(dx*dx+dy*dy)/4 - dz*100 - dc*10)*dot**12
            weight *= valid[here] & valid[other]
            result[here] += illumination[other]*weight[...,None]
            total[here] += weight
    filtered = result/np.maximum(total[...,None],1e-9)*albedo
    return np.where(valid[...,None],filtered,irradiance)


def render_path_traced(meshes, base_rgb, yaw, resolution, *, samples=8, seed=42, portrait=False):
    """Render an area light, cast shadows and one diffuse bounce in process."""
    width, height = resolution
    if (type(width) is not int or type(height) is not int or min(width,height)<16
            or max(width,height)>2048 or type(samples) is not int or not 1<=samples<=128):
        raise ValueError('Resolution must be 16–2048 pixels and samples 1–128.')
    if not meshes or len(base_rgb)!=3:
        raise ValueError('Provide meshes and a three-component fallback color.')
    angle = np.deg2rad(yaw)
    rotation = np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    primary = np.asarray(meshes[0].vertices) @ rotation.T
    if not len(primary) or not len(meshes[0].faces):
        raise ValueError('At least one nonempty triangle mesh is required.')
    low, high = primary.min(axis=0), primary.max(axis=0)
    span = max(.0001, high[1]-low[1])
    center = (low+high)*.5
    dist = span*2.4
    focal = height*.84*dist/span
    if portrait:
        center[1] = low[1]+span*.9
        focal *= 3.7
    else:
        inv = 1/np.maximum(.25,dist-primary[:,2])
        focal = min(focal,.46*width/max(np.max(np.abs(primary[:,0]-center[0])*inv),1e-8),
                    .46*height/max(np.max(np.abs(primary[:,1]-center[1])*inv),1e-8))
    (triangles,normals,uv), surface, materials = _scene(meshes, rotation)
    bvh = _BVH(triangles)
    rng = np.random.default_rng(seed)
    yy,xx = np.mgrid[:height,:width]
    accumulated = np.zeros((width*height,3),dtype=np.float64)
    indirect = np.zeros_like(accumulated)
    guide_color = np.zeros_like(accumulated)
    guide_normal = np.zeros_like(accumulated)
    guide_depth = np.zeros(width*height)
    guide_count = np.zeros(width*height)
    guide_skin = np.zeros(width*height)
    camera = np.array([center[0],center[1],dist])
    emitter = center+span*np.array([1.0,1.25,1.6])
    u = span*np.array([.95,0.,0.]); v = span*np.array([0.,.72,0.])
    # The rectangle lies in a plane parallel to the image plane.
    light_normal = np.array([0., 0., -1.])
    area = np.linalg.norm(np.cross(u,v))
    background = _linear(np.array([.60,.61,.62]))
    ambient = np.array([.30,.32,.34])
    strength = float(np.clip(meshes[0].metadata.get('subsurface_scattering', .7), 0., 1.))
    for sample_index in range(samples):
        jitter = rng.random((width*height,2))
        dirs = np.column_stack(((xx.ravel()+jitter[:,0]-width*.5)/focal,
                                (height*.5-yy.ravel()-jitter[:,1])/focal,
                                -np.ones(width*height)))
        dirs = _unit(dirs)
        origins = np.broadcast_to(camera,dirs.shape).copy()
        throughput = np.ones_like(dirs)
        active = np.arange(len(dirs))
        for bounce in range(2):
            length, ids, bary = bvh.intersect(origins,dirs)
            miss = ids<0
            if bounce==0:
                accumulated[active[miss]] += throughput[miss]*background
            else:
                indirect[active[miss]] += throughput[miss]*ambient
            hit = ~miss
            if not hit.any():
                break
            active, origins, dirs, throughput = active[hit], origins[hit], dirs[hit], throughput[hit]
            length, ids, bary = length[hit], ids[hit], bary[hit]
            p = origins+dirs*length[:,None]
            color,n,rough,metal = _material(ids,bary,triangles,normals,uv,surface,materials,base_rgb,dirs)
            n = np.where((np.sum(n*dirs,axis=1)>0)[:,None], -n, n)
            if bounce==0:
                guide_color[active] += color
                guide_normal[active] += n
                guide_depth[active] += length
                guide_count[active] += 1
                skin = _is_skin(ids, bary, uv, surface, materials)
                guide_skin[active] += skin
            # Stratify light samples across a square grid for stable shadows.
            light_random = rng.random((len(p),2))
            light_random[:,0] = (light_random[:,0]+sample_index)/samples
            light_points = emitter+(light_random[:,0:1]-.5)*u+(light_random[:,1:2]-.5)*v
            delta = light_points-p
            distance = np.linalg.norm(delta,axis=1)
            light = delta/np.maximum(distance[:,None],1e-10)
            incidence = np.maximum(-light@light_normal,0)
            _, blocker, _ = bvh.intersect(p+n*max(span*1e-5,1e-6),light,np.maximum(distance-1e-5,0))
            flux = 9.0*area*incidence/np.maximum(distance**2,1e-8)
            flux[blocker>=0] = 0
            diffuse, specular = _brdf(color,n,-dirs,light,rough,metal)
            if bounce == 0 and strength > 0 and skin.any():
                # Geometric normals avoid sending refracted rays outside the
                # mesh when the tangent-space normal map has steep details.
                tri = triangles[ids[skin]]
                geo = _unit(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]))
                geo = np.where((np.sum(geo*dirs[skin],axis=1)>0)[:,None], -geo, geo)
                volume = _scatter_skin(p[skin], dirs[skin], geo, light_points[skin],
                                       light_normal, area, bvh, triangles, uv,
                                       surface, materials, rng)
                indirect[active[skin]] += (throughput[skin]*color[skin]
                                           *(1-metal[skin,None]) * volume
                                           * (.18*strength))
                diffuse[skin] *= 1-.18*strength
            indirect[active] += throughput*diffuse*flux[:,None]
            accumulated[active] += throughput*specular*flux[:,None]
            if bounce == 0:
                # A small frontal softbox supplies the corneal catchlight.
                small = center+span*np.array([.22,.50,1.95])
                small = small + span*np.column_stack(((rng.random(len(p))-.5)*.17,
                                                        (rng.random(len(p))-.5)*.13,
                                                        np.zeros(len(p))))
                ray = small-p
                light_distance = np.linalg.norm(ray,axis=1)
                light_dir = ray/np.maximum(light_distance[:,None],1e-9)
                _, shadow, _ = bvh.intersect(p+n*max(span*1e-5,1e-6),light_dir,
                                             np.maximum(light_distance-1e-5,0))
                weight = 95*.17*.13*span*span*np.maximum(light_dir[:,2],0)/np.maximum(light_distance**2,1e-8)
                weight[shadow>=0] = 0
                light_diffuse, light_spec = _brdf(color,n,-dirs,light_dir,rough,metal)
                indirect[active] += throughput*light_diffuse*weight[:,None]
                accumulated[active] += throughput*light_spec*weight[:,None]
            if bounce == 1:
                break
            r1,r2 = rng.random((2,len(p)))
            radius = np.sqrt(r1); phi = 2*np.pi*r2
            axis = np.eye(3)[np.argmin(abs(n),axis=1)]
            tangent = _unit(np.cross(axis,n)); bitangent = np.cross(n,tangent)
            dirs = _unit(tangent*(radius*np.cos(phi))[:,None]+bitangent*(radius*np.sin(phi))[:,None]+n*np.sqrt(1-r1)[:,None])
            origins = p+n*max(span*1e-5,1e-6)
            throughput *= color*(1-metal[:,None])*.96
    # Filtering irradiance only leaves the exported albedo pattern intact.
    diffuse = indirect.reshape(height,width,3)/samples
    diffuse = _denoise_diffuse(diffuse,guide_color.reshape(height,width,3),
                               guide_normal.reshape(height,width,3),
                               guide_depth.reshape(height,width),guide_count.reshape(height,width))
    mask = (guide_skin > guide_count*.75).reshape(height,width)
    z = (guide_depth/np.maximum(guide_count,1)).reshape(height,width)
    # Screen-space exchange approximates additional multiple scattering. It
    # preserves surface reflection and stops at depth and material gaps.
    _diffuse_skin(diffuse, mask, z, focal/dist, strength, linear=True)
    result = _srgb(np.clip(accumulated.reshape(height,width,3)/samples+diffuse,0,1))
    return Image.fromarray(np.round(result*255).astype(np.uint8),'RGB')

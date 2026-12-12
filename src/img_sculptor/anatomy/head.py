"""Fit the CC0 hm08 head, attached eyes and a swept-back groom in metres, Y up."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np
import trimesh
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from img_sculptor.anatomy.materials import _skin_base_rgb
from img_sculptor.anatomy.skin_envelope import _limb_tube, _loft_tube


@lru_cache(maxsize=1)
def _template():
    path = files('img_sculptor').joinpath('resources/head.npz')
    with path.open('rb') as f, np.load(f, allow_pickle=False) as data:
        return dict(data)


def _bump(x, y, cx, cy, sx, sy):
    return np.exp(-((x-cx)/sx)**2 - ((y-cy)/sy)**2)


def _shape(vertices, lm, genome, fit, *, eyeball=False, identity=None):
    """One continuous warp shared by the eyelids, eyes, eyebrows and scalp."""
    x, y, z = np.asarray(vertices).T
    u = np.abs(x)
    front = np.clip((z-.65)/.52, 0, 1)
    jaw = _bump(u, y, .33, 6.52, .45, .34)
    cheek = _bump(u, y, .45, 7.05, .24, .2)
    bridge = _bump(u, y, 0, 7.04, .14, .31)
    lips = _bump(u, y, 0, 6.625, .212, .094)
    eyes = _bump(u, y, .31, 7.28, .33, .23)
    dx = x*(.18*(genome.jaw_prominence-.55)+.19*(genome.biological_dimorphism-.5))*jaw
    # Image-derived relative breadth is small, local to the lower face and
    # shared by the skin, mouth insert and other head-bound components.
    dx += x*fit.get("jaw_width", 0)*jaw
    dx += x*fit.get("cheek_width", 0)*_bump(u, y, .45, 7.05, .24, .08)
    dx += x*fit.get("mouth_width", 0)*np.exp(-((u/.31)**4)-((y-6.625)/.135)**4)
    dx += x*.10*(genome.cheekbone_prominence-.5)*cheek
    dx += np.tanh(x/.092)*eyes*fit.get("eye_spacing", 0)
    dy = eyes*fit.get("eye_height", 0) + lips*fit.get("mouth_height", 0)
    dy += (y-6.625)*.54*(genome.lip_fullness-.5)*lips
    nose = _bump(u, y, 0, 6.92, .17, .14)
    dx += x*fit.get("nose_width", 0)*nose
    dz = (.118*(genome.nose_bridge_height-.5)*bridge + .068*(genome.lip_fullness-.5)*lips
          + .075*(genome.cheekbone_prominence-.55)*cheek + fit.get("nose_depth", 0)*nose)
    dz += fit.get("chin_depth", 0)*_bump(u, y, 0, 6.36, .31, .12)
    # Soften the jaw and draw back the ear tips without scaling the cranium.
    ear = _bump(u, y, .88, 7.14, .14, .32)
    x = x*(1-.058*ear)
    z = z-.050*ear
    # Let the outer corners of the lips turn slightly upwards. A small,
    # smooth closure reduces the base template's parted neutral mouth.
    dy += .015*_bump(u, y, .20, 6.63, .103, .085)
    dy -= .0033*np.tanh((y-6.608)/.006)*_bump(u, y, 0, 6.608, .22, .042)
    # Preserve the socket's topology. Shape the upper arch, its recessed
    # crease and the lower lid roll in the same frame as the eyeball.
    side = np.tanh(x/.14)
    if not eyeball:
        # Surface folds follow the skin and lash roots, leaving the cornea smooth.
        arch = 7.331 - 2.95*(u-.322)**2
        rim = 7.239 + 1.65*(u-.305)**2
        lid = np.exp(-((u-.315)/.142)**4)
        dy += (.0015 + .002*side)*lid*np.exp(-((y-arch)/.049)**2)
        dy -= .001*lid*np.exp(-((y-rim)/.035)**2)
        dy += .009*_bump(u, y, .439, 7.285, .074, .087)
        dz += lid*(.005*np.exp(-((y-arch-.011)/.021)**2)
                   - .009*np.exp(-((y-arch-.048)/.016)**2)
                   + .004*np.exp(-((y-rim+.012)/.019)**2))
        # Round the inner corner and soften the transition into the tear trough.
        dz += .006*_bump(u, y, .196, 7.269, .016, .013)
        dz -= .007*_bump(u, y, .229, 7.175, .104, .042)
        # A rolled upper fold and shallow infraorbital hollow follow the
        # curve of the socket, tapering away before the temple.
        maturity = np.clip((genome.age_years-22)/45, 0, 1)
        dz += lid*((.006+.007*maturity)*np.exp(-((y-arch-.073)/.030)**2)
                   - (.004+.008*maturity)*np.exp(-((y-rim+.057)/.020)**2))
        # Broader tissue over the upper lid folds back into the orbit.
        # Fade out at the lid edge to keep the eye opening and lash roots
        # registered. Age controls shallow local form, not a measured trait.
        above_edge = np.clip((y-arch-.020)/.035, 0., 1.)
        upper_fold = (np.exp(-((y-arch-.074)/.041)**2)
                      - .55*np.exp(-((y-arch-.122)/.040)**2))
        dz += lid*above_edge*(.008+.006*maturity)*upper_fold
        # A broad malar transition carries the lower lid into the cheek,
        # with a subtle hollow at its lower edge. Stay below the socket.
        cheek_fade = np.clip((rim-y-.045)/.045, 0., 1.)
        dz += cheek_fade*(.009*_bump(u, y, .405, 7.075, .14, .10)
                          - (.003+.005*maturity)*_bump(u, y, .30, 7.105, .115, .05))
        # Nasolabial contour tracks from beside the nose to the corner of
        # the mouth. Limit it to exterior skin so the lip seam is unchanged.
        outside_mouth = np.clip((y-6.70)/.04, 0., 1.)*np.clip((z-1.30)/.12, 0., 1.)
        fold_x = .22+.46*(6.94-y)
        fold = np.exp(-((u-fold_x)/.035)**2-((y-6.82)/.13)**4)
        dz -= outside_mouth*(.003+.007*maturity)*fold
        # Paired philtral ridges end at the peaks of the upper lip. Keep
        # the inner mouth lining recessed and the corners soft.
        outer = np.clip((z-1.47)/.07, 0, 1)
        bow = _bump(u, y, .064, 6.682, .044, .034)
        dy += outer*(.009*bow - .005*_bump(u, y, 0, 6.676, .033, .04))
        dz += outer*(.009*bow + .008*_bump(u, y, .053, 6.739, .023, .064)
                     - .007*_bump(u, y, 0, 6.748, .033, .056)
                     + .012*_bump(u, y, .059, 6.556, .092, .032)
                     - .008*_bump(u, y, .044, 6.504, .128, .025))
    # Small coherent differences between the two sides are a modeling
    # prior. Shared offsets keep the lids, lashes and eyes registered.
    dy += side*(.005*eyes + .009*_bump(u, y, .315, 7.49, .25, .10)
                + .008*_bump(u, y, .185, 6.63, .119, .10))
    # Optional image-derived difference relative to the detected mouth line
    # translates the lid margins and eyeballs together on each side.
    dy += side*eyes*fit.get("eye_asym", 0.)
    # These coherent submillimeter differences are a neutral anatomical
    # prior, rather than a claim about the photographed person's asymmetry.
    dx += .008*nose - .006*lips + .003*_bump(u, y, .09, 6.71, .13, .10)
    dz += side*(.009*cheek + .005*jaw + .004*lips)
    # Tuck the nape inside the collar. The lower section sits below the
    # jacket opening and blends to the undeformed jaw above it.
    base = np.clip((6.65-y)/.56,0,1)
    z = z + .151*base
    x = x * (1-.095*base)
    if identity is not None:
        from img_sculptor.anatomy.face_identity import displacement
        x, y, z = np.asarray([x, y, z]) + displacement(np.asarray(vertices), identity).T
    # Align the occiput and neck separately from the projecting chin.
    return np.column_stack(((x+dx*front)*lm.head_width/1.54,
                            lm.y_chin+(y-6.17+dy*front)*lm.head_height/2.40,
                            (z-.51+dz*front)*lm.head_depth/2.065))


def _eyes(lm, genome, fit, segments=48, *, identity=None):
    eyes = []
    for sign in (-1, 1):
        # Higher-profile portraits need a smooth corneal contour at close range.
        eye = trimesh.creation.icosphere(subdivisions=5 if segments >= 64 else 4)
        direction = eye.vertices.copy()
        # The cornea rises slightly above the sclera. Its UV origin is the
        # optical axis, independent of either socket's position in the head.
        points = direction*[.142, .142, .142] + [sign*.30775, 7.28415, 1.24535]
        points[:, 2] += .014*np.maximum(direction[:, 2], 0)**20
        # A narrow meniscus follows the lower lid. It is built into the closed
        # ocular surface so the normal and the wet highlight survive export.
        # Its height is roughly 0.2 mm for a 1.7 m figure; the lid is a prior.
        x, y, z = direction.T
        lower = -.32*np.sqrt(np.maximum(0., 1-(x/.82)**2))
        upper = .33*np.maximum(0., 1-(x/.86)**2)
        meniscus = (np.exp(-((y-lower)/.022)**2)
                    + .55*np.exp(-((y-upper)/.024)**2))*np.clip((.82-np.abs(x))/.12, 0, 1)
        meniscus *= np.clip((z-.25)/.3, 0, 1)
        points += direction*(.0018*meniscus[:, None])
        eye.vertices = _shape(points, lm, genome, fit, eyeball=True, identity=identity)
        uv = np.clip(.5+.5*direction[:, :2], .001, .999)
        eye.visual = trimesh.visual.TextureVisuals(uv=uv)
        eyes.append(eye)
    return trimesh.util.concatenate(eyes)


@lru_cache(maxsize=4)
def _scalp(steps):
    """Trace rays to the template's cranial hull from the inside."""
    n = max(56, steps)
    a = np.linspace(-np.pi, np.pi, n, endpoint=False)[None, :]
    t = np.linspace(0, 1, n//2)[:, None]
    hairline = PchipInterpolator([0,.2,.53,.86,1.04,1.19,1.32,1.55,1.81,2.10,2.6,np.pi],
                                 [.66,.69,.591,.36,.22,-.26,-.11,.071,.016,-.49,-.70,-.74])
    # A few unequal, low-amplitude undulations break the formerly mirrored
    # outline while keeping the measured forehead and temple positions.
    start = (hairline(abs(a)) + .022*np.sin(2.4*a+.18)*np.exp(-(a/1.4)**4)
             + .013*np.sin(7*a+.35) + .009*np.sin(17*a+.8)
             + .004*np.sin(29*a-.4))
    phi = start+(1.553-start)*t
    rays = np.stack((np.sin(a)*np.cos(phi), np.sin(phi), np.cos(a)*np.cos(phi)), axis=2)
    center = np.array([0.,7.43,.55])
    planes = _template()["scalp"].astype(float)
    normal = planes[:, :3]
    inverse = normal / (-planes[:, 3:]-normal@center[:, None])
    flat = rays.reshape(-1, 3)
    radius = np.concatenate([1/(block@inverse.T).max(1) for block in np.array_split(flat, 12)])
    # The offset part and broad, shallow waves suggest sections drawn back to
    # the tie. Surface fibers later follow the same angular flow.
    flow = a + .83*t*np.sin(a) + .055*t*(1-t)*np.cos(a)
    volume = np.broadcast_to(.035 + .083*np.sin(t*np.pi*.82), flow.shape).copy()
    volume += (.012*np.sin(8*flow+1.4*t) + .005*np.sin(15*flow-2*t))*np.sin(np.pi*t)**.65
    volume += .004*np.sin(33*flow)
    # A shallow, asymmetric part begins behind the hairline and tapers
    # before the crown. It is a groom prior, not an inferred hair pattern.
    # Keeping the groove above the support surface avoids a detached cap.
    part_angle = .18+.045*t
    part_fade = np.clip(t/.10,0,1)*np.clip((.73-t)/.20,0,1)
    volume -= .040*np.exp(-((a-part_angle)/.075)**2)*part_fade
    # The frontal edge lies close to the skin. Let volume build gradually
    # behind the fine root hairs, leaving clearance around the ears.
    taper = np.exp(-(t/.072)**2) * np.clip((1.6-abs(a))/.55, 0, 1)
    volume = volume*(1-taper) + .004*taper
    crown = center + rays*(radius.reshape(phi.shape)+volume)[..., None]
    return crown, flow, rays


def _strands(paths, radii):
    """Parallel tapered tubes with closed ends, batched into one mesh."""
    count, length = paths.shape[:2]
    tangent = np.gradient(paths, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-12)
    normal = np.zeros_like(tangent)
    first = tangent[:, 0]
    axis = np.eye(3)[np.argmin(abs(first), axis=1)]
    normal[:, 0] = np.cross(first, axis)
    for i in range(length):
        if i:
            normal[:, i] = normal[:, i-1] - np.sum(normal[:, i-1]*tangent[:, i], axis=1)[:, None]*tangent[:, i]
        normal[:, i] /= np.maximum(np.linalg.norm(normal[:, i], axis=1, keepdims=True), 1e-12)
    across = np.cross(tangent, normal)
    offset = np.stack((normal, across, -normal, -across), axis=2)
    vertices = paths[:, :, None, :] + radii[:, :, None, None]*offset
    ids = np.arange(count*length*4).reshape(count, length, 4)
    a, b = ids[:, :-1].ravel(), np.roll(ids[:, :-1], -1, axis=2).ravel()
    faces = np.vstack((np.column_stack((a,b,b+4)), np.column_stack((a,b+4,a+4)),
                       ids[:,0,[0,2,1]], ids[:,0,[0,3,2]], ids[:,-1,[0,1,2]], ids[:,-1,[0,2,3]]))
    mesh = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces, process=False)
    uv = np.column_stack((np.repeat(np.linspace(.26,.74,count), length*4),
                          np.tile(np.repeat(np.linspace(0,1,length), 4),count)))
    return mesh, uv


def _locks(cap, rays, tail, radii, steps, unit, shape):
    from scipy.ndimage import map_coordinates
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(81)
    # Dense, independently curved surface fibers create actual changing
    # highlights when the model turns.  Twelve points per strand bound the
    # cost relative to the older sparse, sixteen-point locks.
    n = steps*12
    t = np.linspace(0, 1, 12)[None, :]
    # Follow the actual scalp from the hairline over the temples and crown.
    root = np.linspace(-2.65, 2.65, n, endpoint=False)[:, None]
    root += rng.uniform(-.65, .65, (n, 1))*(5.30/n)
    # Leave a narrow, irregular part between the fibers, with all counts and
    # the independent ponytail range unchanged.
    delta = root-.18
    root += .045*np.tanh(delta/.022)*np.exp(-(delta/.12)**4)
    # Invert the scalp texture flow so geometry and painted fibres share
    # the same stroke direction instead of crossing at the temples.
    angle = root + np.zeros_like(t)
    for _ in range(4):
        angle = root - .83*t*np.sin(angle) - .055*t*(1-t)*np.cos(angle)
    angle += .010*np.sin(7*t+5*root) + rng.uniform(-.012,.012,(n,1))*np.sin(np.pi*t)
    # Most roots start near the hairline; a subset grows from farther back.
    # Their paths keep the same sweep and terminate at the crown.
    interior = rng.random((n,1)) < .23
    origin = np.where(interior, rng.uniform(.08,.26,(n,1)), rng.uniform(0,.035,(n,1)))
    height = np.clip(origin+t*(.91-.12*abs(root)-origin), 0, .97)
    coords = [height*(len(cap)-1), (angle/(2*np.pi)+.5)*cap.shape[1]]
    def sample(field):
        return np.stack([map_coordinates(channel, coords, order=1, mode='nearest')
                         for channel in np.moveaxis(field, -1, 0)], axis=-1)
    # Most fibres remain close to the scalp. A small, deterministic subset
    # lifts away near the crown to break up the outline without detached roots.
    flyaway = (rng.random((n, 1)) < .075) * rng.uniform(.028, .071, (n, 1))
    lift = (.001 + (.009+.013*rng.random((n,1)))*np.sin(np.pi*t)**.8
            + flyaway*np.sin(np.pi*t)**1.5)
    # Unequal locks share a bend along their lengths. Taper the bend at
    # either end to preserve the cap anchors and crown attachment.
    coords[1] += (cap.shape[1]/(2*np.pi) * np.sin(np.pi*t)**2 *
                  (.023*np.sin(13*root+4*t) + .013*np.sin(31*root-6*t)))
    paths = sample(cap) + sample(rays)*lift[..., None]
    # Each fine hair starts slightly beyond the cap edge and flows into it.
    # Anchoring on the cap avoids the old disconnected temple wisps. Short,
    # tapered tips vary in length and lie close to the underlying forehead.
    count = steps*2 + steps//2
    fringe_pos = np.linspace(-1., 1., count)[:, None]
    fringe = 1.28*np.sign(fringe_pos)*abs(fringe_pos)**1.15
    fringe += rng.uniform(-.015, .015, fringe.shape)
    from_edge = fringe - .12*np.sin(fringe)*t + .005*np.sin(t*5+fringe*9)
    height = .004 + .12*t + rng.uniform(0, .009, fringe.shape)
    coords = [height*(len(cap)-1), (from_edge/(2*np.pi)+.5)*cap.shape[1]]
    # Project the short tips just above the convex forehead surface. The lift
    # fades into the cap, keeping the attachment continuous.
    baby = sample(cap) + sample(rays)*(.002 + .006*(1-t)**2)[...,None]
    length = rng.uniform(.012, .065, fringe.shape)
    length *= .7 + .3*np.sin(fringe*7+.8)**2
    # A few asymmetric wisps extend beyond the close hairline, with roots
    # still attached to the underlying groom.
    length += (rng.random((count, 1)) < .12)*rng.uniform(.025, .065, (count, 1))
    # A few short side wisps soften the transition between the hairline
    # and temple. Their tips fade toward the head instead of extending to
    # the jaw or disconnecting from the main scalp.
    temple = np.clip((abs(fringe)-.86)/.36, 0, 1)
    length += temple*(.008+.017*(.5+.5*np.sin(13*fringe+.3)))
    baby[:,:,1] -= length*(1-t)**2
    paths = np.concatenate((paths, baby))
    # Build the scalp and hairline using twelve stations. Only the tail
    # receives a denser curve, avoiding unnecessary growth in the GLB.
    thickness = rng.uniform(.0012,.0029,(len(paths),1))*(.15+.85*np.sin(np.pi*t)**.45)
    thickness[n:n+count] = (rng.uniform(.00075,.00145,(count,1))
                            * (.08+.92*np.sin(np.pi*t)**.8))
    # Insert an additional fine fiber between neighboring short hairline
    # paths. Interpolation keeps its roots on the same underlying scalp while
    # increasing coverage without changing the ponytail or its random stream.
    if steps >= 96:
        # Reserve the original 12 stations per strand and stay inside the
        # groom vertex budget by distributing extra fibers across the brow.
        i = np.linspace(0, count-2, 3*steps//2).round().astype(int)
        interleaved = .5*(baby[i] + baby[i+1])
        mid_width = .78*.5*(thickness[n+i] + thickness[n+i+1])
        paths = np.concatenate((paths, interleaved))
        thickness = np.concatenate((thickness, mid_width))
    scalp, scalp_uv = _strands(shape(paths.reshape(-1,3)).reshape(paths.shape), thickness*unit)
    # Double the samples along the ponytail. The underlying curve and radius
    # taper are continuous and the roots remain at the existing tie.
    tail_t = np.linspace(0, 1, 24)[None, :]
    curve = CubicSpline(np.linspace(0,1,len(tail)),tail,axis=0,bc_type="natural")
    center = curve(tail_t)
    direction = np.gradient(center[0], axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    axis = np.empty_like(direction)
    axis[0] = np.cross(direction[0], [1.,0.,0.])
    axis[0] /= np.linalg.norm(axis[0])
    for k in range(1, len(direction)):
        # Parallel transport prevents a rapidly spinning cross section where
        # the tail path flattens or changes direction.
        axis[k] = axis[k-1] - np.dot(axis[k-1], direction[k])*direction[k]
        axis[k] /= max(np.linalg.norm(axis[k]), 1e-9)
    axis = axis[None]
    tail_count = 3*steps//2
    a = (np.linspace(0,2*np.pi,tail_count, endpoint=False)[:, None]
         + .38*tail_t + rng.uniform(-.025,.025,(tail_count,1))*np.sin(np.pi*tail_t))
    clump = .025*np.cos(7*a + 1.4*tail_t) + .014*np.sin(11*a - 2*tail_t)
    extent = .78*PchipInterpolator(np.linspace(0,1,len(tail)),radii)(tail_t)*(.9+.17*rng.random((len(a),1)) + clump*tail_t)
    locks = center + (extent*np.cos(a))[...,None]*[1,0,0] + (.86*extent*np.sin(a))[...,None]*axis
    locks[:,:,1] -= rng.uniform(.015,.14,(len(a),1))*tail_t**6
    width = 2*rng.uniform(.0018,.004,(len(locks),1))*(.15+.85*np.sin(np.pi*tail_t)**.45)
    tail_mesh, tail_uv = _strands(shape(locks.reshape(-1,3)).reshape(locks.shape), width*unit)
    first = len(scalp.vertices)
    mesh = trimesh.util.concatenate((scalp, tail_mesh))
    uv = np.concatenate((scalp_uv, tail_uv))
    mesh.metadata['tail_guide'] = shape(tail).tolist()
    mesh.metadata['tail_vertex_range'] = [first, len(mesh.vertices)]
    return mesh, uv


def _groom(steps, shape, unit):
    cap, flow, rays = _scalp(steps)
    scalp, uv = _loft_tube(shape(cap.reshape(-1, 3)).reshape(cap.shape))
    uv[:-2, 0] = np.clip(.5+flow.ravel()/(2*np.pi), 0, 1)
    parts = [('hair', scalp, uv)]
    tail = np.array([[0,6.99,-.11], [0,6.96,-.48], [.028,6.92,-.61], [.055,6.78,-.79],
                     [.078,6.57,-.79], [.11,6.36,-.775], [.115,6.16,-.73], [.09,6.07,-.65]])
    radii = np.array([.19,.157,.195,.245,.236,.215,.16,.07])
    def lock(name, path, radius, sides):
        mesh, local = _limb_tube(shape(path), list(zip(radius, radius*.85)), sides)
        if name == 'hair':
            mesh.metadata['tail_guide'] = shape(tail).tolist()
        parts.append((name, mesh, local))
    # Leave room around the underlayer for individually moving surface locks.
    from scipy.interpolate import CubicSpline
    u = np.linspace(0, 1, len(tail))
    fine = np.linspace(0, 1, 25)
    core = CubicSpline(u, tail, axis=0, bc_type="natural")(fine)
    core_radius = PchipInterpolator(u, radii)(fine)
    lock('hair', core, core_radius*unit*.57, 24)
    lock('zip', tail[[1,2]], np.array([.183,.202])*unit, 16)
    if steps >= 64:
        parts.append(('hair', *_locks(cap, rays, tail, radii, steps, unit, shape)))
    return parts


def lash_paths():
    """Tapered upper and lower lash paths rooted along the smooth hm08 lids."""
    rng = np.random.default_rng(173)
    paths = []
    f = np.linspace(0, 1, 6)[None, :]
    # Points sampled along the two outer lid margins of the packaged mesh.
    stations = [.21, .24, .27, .31, .35, .38, .405, .42, .437]
    for direction, count, heights, depths in (
        (1, 70, [7.295,7.313,7.327,7.334,7.334,7.329,7.319,7.315,7.303],
         [1.393,1.399,1.407,1.411,1.407,1.400,1.390,1.382,1.371]),
        (-1, 35, [7.253,7.245,7.241,7.237,7.240,7.246,7.252,7.261,7.273],
         [1.382,1.392,1.398,1.403,1.397,1.389,1.378,1.368,1.357]),
    ):
        margin = PchipInterpolator(stations, np.column_stack((heights, depths)))
        for sign in (-1, 1):
            q = (np.arange(count)[:, None] + rng.uniform(.12, .88, (count, 1))) / count
            x = .21 + .227*q
            y, z = np.moveaxis(margin(x), -1, 0)
            y += rng.uniform(-.002, .002, q.shape)
            length = (.48+.52*np.sin(np.pi*q)**.55)*rng.uniform(.71, 1.13, q.shape)
            if direction < 0:
                length *= rng.uniform(.34, .57, q.shape)
                y += .002
            fan = .042*(q-.32) + rng.normal(0., .007, q.shape)
            curl = rng.uniform(.024, .043, q.shape)*f**2.1 - .005*f
            paths.append(np.stack((sign*(x+fan*length*f),
                                   y+direction*curl*length,
                                   z-.006+.065*length*np.sin(1.45*f)), axis=-1))
    return np.concatenate(paths)


def oral_surface():
    """Recessed lining spanning both lip corners in head template space."""
    mesh = trimesh.creation.icosphere(subdivisions=2)
    inner = mesh.vertices*[.305,.067,.021]+[0,6.61,1.461]
    # Keep the corners inside the cheek but ahead of the pale inner wall.
    inner[:, 2] -= 1.25*inner[:, 0]**2
    mesh.vertices = inner
    return mesh


def build_head(lm, genome, segments=48, fit=None):
    from img_sculptor.anatomy.face_identity import fit_identity
    fit, identity = fit_identity(fit)
    def shape(points):
        return _shape(points, lm, genome, fit, identity=identity)
    data = _template()
    key = "smooth" if segments >= 64 else "base"
    v = data[key].astype(float)
    face = trimesh.Trimesh(vertices=shape(v[:, :3]), faces=data[key+'_faces'].copy(), process=False)
    parts = [('face', face, v[:, 3:])]
    # A recessed dark oral surface prevents the back of the mouth from
    # picking up skin highlights through the narrow opening between lips.
    oral = oral_surface()
    oral.vertices = shape(oral.vertices)
    # The morph exporter uses the same path order for both lid margins.
    if segments >= 64:
        lashes = lash_paths()
        f = np.linspace(0,1,lashes.shape[1])[None, :]
        thickness = lm.head_height*.00037*np.maximum(1-f,.016)**.8*np.ones((len(lashes),1))
        parts.append(('brow', *_strands(shape(lashes.reshape(-1,3)).reshape(lashes.shape),thickness)))
    parts.append(('crease', oral, np.full((len(oral.vertices),2), .5)))
    parts.extend(_groom(segments, shape, lm.head_width/1.54))
    return parts, _eyes(lm, genome, fit, segments, identity=identity)


def paint_face(genome, size=512, seed=42):
    """Modulate a head-only albedo sample, adding fine pores and pigmentation."""
    rng = np.random.default_rng(seed)
    row, col = np.indices((size, size), dtype=np.float32)
    x = abs((col/(size-1)-.5)*700)
    y = row/(size-1)*576
    pigment = Image.fromarray(_template()['pigment']).resize((size, size), Image.Resampling.LANCZOS)
    noise = rng.standard_normal((size, size), dtype=np.float32)
    coarse = gaussian_filter(noise, max(1, size/64))
    coarse /= max(float(coarse.std()), 1e-6)
    med = gaussian_filter(noise, .62)
    skin = _skin_base_rgb(genome)
    color = np.asarray(pigment, dtype=np.float32) * (skin / [231, 194, 169])
    fade = np.clip((326-x)/45,0,1)*np.clip((548-y)/44,0,1)
    color = skin + (color-skin)*fade[...,None]
    color += coarse[..., None]*[2.8,1.3,1.1] + med[..., None]*[3.,2.4,2.]
    for cx, cy, sx, sy, tint in (
        (101,340,55,47,(9,-3,-3)), (73,285,45,23,(-19,-21,-18)),
        (66,313,37,13,(-9,-10,-8)), (77,245,55,20,(-20,-19,-16)),
        (0,352,29,24,(5,-3,-4)), (0,372,27,8,(-13,-15,-12)),
        (0,421,50,18,(-4,-6,-8)), (0,472,34,15,(-10,-11,-9)),
    ):
        color += _bump(x, y, cx, cy, sx, sy)[...,None]*tint
    # Feathered brows follow the eye loops in this particular atlas.
    q = (x-76)/53
    line = 249-10*(1-q*q)-4*q
    brow = np.exp(-((y-line)/(5.3-2.5*np.clip(q,-1,1)))**2) * np.clip((1-abs(q))*5,0,1)
    brow *= np.clip(.72+.23*med+.23*np.sin(x*1.84+y*1.23),0,1)
    color = color*(1-brow[...,None]) + brow[...,None]*[32,22,19]
    mouth_line = np.exp(-((y-427)/9)**2 - (x/40)**4)
    color *= 1-.62*mouth_line[...,None]
    rough = np.clip(.52+.02*coarse+.024*med-.12*_bump(x,y,0,340,38,57)
                    -.10*_bump(x,y,0,420,47,24), .29,.74)
    relief = med*genome.pore_detail*.15
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx,-dy,np.ones_like(dx)),axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    return {"albedo": np.clip(color,0,255).astype(np.uint8),
            "roughness": (rough*255).astype(np.uint8),
            "normal": np.clip((normal*.5+.5)*255,0,255).astype(np.uint8)}

"""Generate coarse flat panels in metres and drape them on moving contact proxies."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from img_sculptor.anatomy.cloth_contact import separate_triangles, sweep_vertex_triangles


@dataclass(frozen=True)
class Fabric:
    name: str
    ease: float
    weft: float
    shear: float
    bend: float
    damping: float
    tether: float
    friction: float
    separation_m: float


# Solver presets at 60 Hz. Dimensionless coefficients are artistic priors.
SHELL = Fabric("softshell", .008, .84, .46, .13, .12, .080, .42, .003)
TROUSERS = Fabric("stretch_twill", .012, .76, .34, .09, .078, .068, .32, .002)


def cut_panels(rest, name, *, separate=False):
    """Unroll the fitted sections into shaped pieces sharing their sewn edges.

    Each course preserves the measured arc lengths plus a small ease allowance.
    The median longitudinal length avoids copying every modeled crease to the cut.
    In separate mode each piece owns its two edges. The added particles
    are paired with their neighbours by row for zero-length stitching.
    """
    rows, cols = rest.shape[:2]
    if cols % 4 or min(rows, cols) < 4 or not np.isfinite(rest).all():
        raise ValueError("Expected finite garment sections and four equal quadrants.")
    if name == "shell":
        cuts = [cols//4, cols//2, 3*cols//4, cols+cols//4]
        labels = ["front_R", "front_L", "back"]
    else:
        cuts = [0, cols//2, cols]
        labels = ["panel_A", "panel_B"]
    fabric = TROUSERS if name.startswith("leg") else SHELL
    joins = []
    panels = {}
    edges = []
    grid = np.arange(rows*cols).reshape(rows, cols)
    for label, first, last in zip(labels, cuts, cuts[1:]):
        idx = np.arange(first, last+1) % cols
        p = rest[:, idx]
        width = np.linalg.norm(np.diff(p, axis=1), axis=2)*(1+fabric.ease)
        height = np.median(np.linalg.norm(np.diff(p, axis=0), axis=2), axis=1)
        u = np.column_stack((np.zeros(rows), np.cumsum(width, axis=1)))
        if label == "front_R":
            u -= u[:, -1:]
        elif label != "front_L":
            u -= .5*u[:, -1:]
        v = np.broadcast_to(np.r_[0, height.cumsum()][:, None], u.shape)
        flat = np.stack([u, v], -1)
        panels[label] = flat.round(6).tolist()
        ids = grid[:, idx]
        if separate:
            extra = grid.size+len(joins)*rows+np.arange(rows)
            joins.append(np.stack([ids[:, -1], extra], axis=1))
            ids[:, -1] = extra
        # Warp, weft, diagonals and two-hop bending constraints.
        for dr, dc, stiffness in ((1,0,1.), (0,1,fabric.weft),
                                  (1,1,fabric.shear), (1,-1,fabric.shear),
                                  (2,0,fabric.bend), (0,2,.8*fabric.bend)):
            left = max(-dc, 0)
            right = len(idx)-max(dc, 0)-int(dc == 0 and not separate)
            a = np.s_[:rows-dr, left:right]
            b = np.s_[dr:, left+dc:right+dc]
            length = np.linalg.norm(flat[a]-flat[b], axis=-1)
            edges.append((ids[a].ravel(), ids[b].ravel(), length.ravel(),
                          np.full(length.size, stiffness)))
    springs = tuple(np.concatenate(items) for items in zip(*edges))
    if separate:
        return panels, springs, np.concatenate(joins)
    return panels, springs


def separate_folds(points, free, cols, gap, reference):
    """Resolve nearby non-neighbour particles on a periodic section grid."""
    pairs = cKDTree(points).query_pairs(gap, output_type="ndarray")
    if not len(pairs):
        return 0
    i, j = pairs.T
    dc = np.abs(i%cols-j%cols)
    far = (np.abs(i//cols-j//cols) > 1) | (np.minimum(dc, cols-dc) > 1)
    active = far & ((free[i]+free[j]) > 0)
    i, j = i[active], j[active]
    d = points[i]-points[j]
    distance = np.linalg.norm(d, axis=1)
    # Coincident particles have no normal. Use their pre-fold direction.
    coincident = distance < 1e-10
    d[coincident] = reference[i[coincident]]-reference[j[coincident]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-10)
    corr = d*((gap-distance)/(free[i]+free[j]))[:, None]
    np.add.at(points, i, corr*free[i, None])
    np.add.at(points, j, -corr*free[j, None])
    return len(i)


def simulate_panel(rest, targets, pinned, constraints, dt, *, inset, travel, gravity=9.81,
                   seams=None, fabric=SHELL, report=None):
    """Position-based integration with moving pins, friction and unilateral contact.

    Coordinates use metres, seconds and +Y up. Each inferred limb is represented
    by moving tangent planes. The travel bound models an attachment envelope,
    not collision detection against other garments or a measured body.
    """
    if (targets.shape[1:] != rest.shape or pinned.shape != rest.shape[:2]
            or not 0 < dt <= 1/30 or min(inset, travel) < 0
            or not np.isfinite(targets).all() or not np.isfinite(gravity)):
        raise ValueError("Invalid panel, time step or clearance.")
    i, j, length, stiffness = constraints
    seams = np.empty((0, 2), dtype=int) if seams is None else seams
    left, right = seams.T
    count = pinned.size
    source = np.r_[np.arange(count), left]
    free = (~pinned).ravel()[source].astype(float)
    contact_pairs = 0
    triangle_contacts = 0
    swept_contacts = 0
    share = stiffness / np.maximum(free[i]+free[j], 1)
    degree = np.bincount(np.r_[i,j], np.tile(stiffness, 2), minlength=free.size)
    scale = (free/np.maximum(degree, 1))[:, None]
    reference = rest.reshape(-1, 3)
    pos = targets[0].reshape(-1, 3)[source]
    velocity = np.zeros_like(pos)
    result = np.empty_like(targets)
    last = pos.copy()
    # Start the independent boundaries 4 mm apart along their course.
    # The first solver pass sews them. The first stride is pre-roll.
    tangent = (np.roll(rest, -1, axis=1)-np.roll(rest, 1, axis=1)).reshape(-1, 3)[left]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    pos[left] += .002*tangent
    pos[right] -= .002*tangent
    for frame, surface in enumerate(targets):
        target = surface.reshape(-1, 3)[source]
        radial = (surface-surface.mean(axis=1, keepdims=True)).reshape(-1, 3)
        radial = radial[source]
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
        old = pos.copy()
        step = target-last
        pos += ((1-fabric.damping)*velocity*dt + fabric.damping*step)
        pos[:, 1] -= gravity*dt*dt
        # Soft tethers represent the lining. Project displacement along each
        # radial plane after every iteration, then restore exact pin positions.
        pos += fabric.tether*(target-pos)
        pos[free == 0] = target[free == 0]
        for _ in range(5):
            d = pos[j]-pos[i]
            corr = d*(share*(1-length/np.maximum(np.linalg.norm(d, axis=1), 1e-9)))[:, None]
            delta = np.column_stack([np.bincount(i, c, free.size)-np.bincount(j, c, free.size)
                                     for c in corr.T])
            pos += scale*delta
            # Equal inverse masses on matching edges, including coincident
            # pins. Project once per iteration, before moving body contact.
            pos[left] = .5*(pos[left]+pos[right])
            contact_pairs += separate_folds(pos[:count], free[:count], rest.shape[1],
                                            fabric.separation_m, reference)
            pos[right] = pos[left]
            offset = pos-target
            depth = np.sum(offset*radial, axis=1, keepdims=True)
            offset += np.maximum(-inset-depth, 0)*radial
            dist = np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
            pos = target + offset*np.minimum(1, travel/dist)
        # The particle test misses a vertex approaching the middle of a
        # distant face. Resolve those discrete contacts once per time step,
        # then restore attachments and the moving body/travel constraints.
        triangle_contacts += separate_triangles(pos[:count], free[:count], rest.shape[1],
                                                fabric.separation_m)
        swept_contacts += sweep_vertex_triangles(old[:count], pos[:count], free[:count],
                                                 rest.shape[1], fabric.separation_m)
        pos[right] = pos[left]
        offset = pos-target
        depth = np.sum(offset*radial, axis=1, keepdims=True)
        offset += np.maximum(-inset-depth, 0)*radial
        dist = np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
        pos = target+offset*np.minimum(1, travel/dist)
        pos[free == 0] = target[free == 0]
        velocity = (pos-old)/dt
        contact = depth[:, 0] < -inset
        velocity[contact] += fabric.friction*(step[contact]/dt-velocity[contact])
        result[frame] = pos[:count].reshape(rest.shape)
        last = target
    if report is not None:
        report.update(fabric=asdict(fabric), stitches=len(left),
                      seam_columns=(left[::rest.shape[0]]%rest.shape[1]).tolist(),
                      final_seam_gap_mm=float(1000*np.linalg.norm(pos[left]-pos[right], axis=1).max(initial=0)),
                      self_contact_projections=contact_pairs,
                      vertex_triangle_contacts=triangle_contacts,
                      swept_vertex_triangle_contacts=swept_contacts)
    return result


def muscle_shape(rest, name, activation):
    """Approximate the pressure of flexing muscle groups under clothing."""
    radial = rest-rest.mean(axis=1, keepdims=True)
    radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1e-8)
    t = np.linspace(0, 1, len(rest))[:, None]
    front = np.clip(.5+.5*radial[..., 2], 0, 1)
    if name.startswith("leg"):
        # Leg courses ascend from cuff to crotch. The two envelopes peak
        # over the front of the thigh and the back of the calf.
        upper = .0036*np.exp(-((t-.79)/.13)**2)*front
        lower = .0030*np.exp(-((t-.34)/.14)**2)*(1-front)
    else:
        # Sleeves descend from shoulder to wrist.
        upper = .0025*np.exp(-((t-.41)/.135)**2)*front
        lower = .0018*np.exp(-((t-.42)/.14)**2)*(1-front)
    a, b = activation
    pressure = a[:, None, None]*upper + b[:, None, None]*lower
    return radial[None]*pressure[..., None]


def tissue_response(rest, targets, linear, tension, body_fat, dt, *, report=None):
    """Couple activated muscle, subcutaneous tissue and a skin contact surface.

    Each coarse sample has two moving radial masses. The body drives the
    inner mass and the outer mass drives the lining. Coefficients are artistic
    priors for a supported garment, not measured tissue properties.
    """
    if not .05 <= body_fat <= .45 or not 0 < dt <= 1/30:
        raise ValueError("Invalid tissue response parameters.")
    fat = (body_fat-.05)/.40
    radial = rest-rest.mean(axis=1, keepdims=True)
    radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-9)
    normals = np.einsum("tijab,ijb->tija", linear, radial)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    pressure = np.sum(tension*radial, axis=-1)
    # Start at equilibrium. The first stride is pre-roll. Backward differences
    # make the response causal, including for nonperiodic motion.
    acceleration = np.zeros_like(pressure)
    acceleration[2:] = np.sum(np.diff(targets, n=2, axis=0)*normals[2:], axis=-1)/dt**2
    acceleration = np.clip(acceleration, -25., 25.)
    output = np.empty_like(pressure)
    inner = pressure[0].copy()
    outer = inner.copy()
    vi, vo = np.zeros_like(inner), np.zeros_like(inner)
    # Increased fat thickness adds inertia and reduces direct transmission.
    mass = 1. + 2.2*fat
    transfer = 1. - .28*fat
    steps = int(np.ceil(dt*360))
    step = dt/steps
    previous_drive = pressure[0]
    previous_acceleration = acceleration[0]
    for i, drive in enumerate(pressure):
        for substep in range(steps):
            # Interpolate the contact inputs throughout the integration step.
            # A frame's abrupt change should not be applied at the start of
            # every substep as if it had already happened for a full frame.
            fraction = (substep+1)/steps
            interpolated_drive = previous_drive + fraction*(drive-previous_drive)
            interpolated_acceleration = (previous_acceleration
                                       + fraction*(acceleration[i]-previous_acceleration))
            link = 2600*(inner-outer) + 46*(vi-vo)
            vi += step*((4700*(interpolated_drive-inner)-68*vi-link)/mass
                        - .12*interpolated_acceleration)
            vo += step*(link-27*vo - (.12+.24*fat)*interpolated_acceleration)
            inner += step*vi
            outer += step*vo
        output[i] = np.clip(transfer*outer, -.004, .006)
        previous_drive = drive
        previous_acceleration = acceleration[i]
    if report is not None:
        report["tissue"] = {
            "model": "two_mass_radial", "body_fat_prior": float(body_fat),
            "peak_skin_motion_mm": float(1000*np.max(abs(output))),
            "peak_difference_from_drive_mm": float(1000*np.max(abs(output-pressure))),
        }
    return normals * output[..., None]


def drape_motion(vertices, descriptor, transforms, dt, *, activation=None, report=None, body_fat=.2):
    """Simulate a sparse garment grid and interpolate its *local* displacement."""
    name, first, rows, cols = descriptor
    y = np.round(np.linspace(0, rows-1, min(rows, 21))).astype(int)
    x = np.round(np.arange(16)*cols/16).astype(int)
    ids = first + y[:, None]*cols + x[None, :]
    rest = vertices[ids].astype(float)
    panels, edges, seams = cut_panels(rest, name, separate=True)
    fabric = TROUSERS if name.startswith("leg") else SHELL
    pinned = np.zeros(rest.shape[:2], bool)
    if name == "shell":
        pinned[-6:] = True
        pinned[:, 8] = True
        pinned[0] = True
    else:
        pinned[:2] = pinned[-2:] = True
    mats = transforms(ids)
    linear = mats[..., :3, :3]
    targets = np.einsum("tijab,ijb->tija", linear, rest) + mats[..., :3, 3]
    contact = targets
    if activation is not None:
        # Driven displacement of the inset arm or leg, before cloth response.
        field = muscle_shape(rest, name, activation)
        contact = targets + tissue_response(rest, targets, linear, field, body_fat, dt, report=report)
        if report is not None:
            report["peak_muscle_proxy_mm"] = float(1000*np.linalg.norm(field, axis=-1).max())
    posed = simulate_panel(rest, contact, pinned, edges, dt,
                           seams=seams, fabric=fabric, report=report,
                           inset=.005, travel=.009 if name == "shell" else .014)
    local = np.linalg.solve(linear, (posed-targets)[..., None])[..., 0]
    # Periodic interpolation closes the seam on the back of each tube.
    field = np.concatenate((local, local[:, :, :1]), axis=2).transpose(1, 2, 0, 3)
    interpolate = RegularGridInterpolator((y, np.r_[x, cols]), field)
    full = interpolate(np.indices((rows, cols)).reshape(2,-1).T)
    return panels, full.transpose(1,0,2)

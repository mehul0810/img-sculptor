"""Bake a level treadmill stride and simulated secondary motion into a skinned GLB."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from img_sculptor.anatomy.hair_dynamics import deform_tail_vertices, simulate_grouped_guides
from img_sculptor.anatomy.panel_dynamics import drape_motion
from img_sculptor.pipeline.biomechanics import (
    GRAVITY, HEEL_DOWN, HEEL_RISE, STANCE, balance, forefoot_share,
    muscle_activation, periodic_derivative, reaction_loads, respond_to_lateral_force,
    segment_centers,
)

FPS = 60
PERIOD = 72
STRIDES_PER_BREATH = 3
CLIP = "walk_with_dynamics"


def stride(bones, soles=None, *, lateral_correction=0., foot_offset=None):
    """Belt-relative IK. Roll the measured sole around the active tread.

    Without a shoe mesh the support surface reduces to a level point.
    """
    p = {b["name"]: np.asarray(b["position"], float) for b in bones}
    phase = np.arange(PERIOD)/PERIOD
    angle = 2*np.pi*phase
    reach = p["hip_L"][1]-p["ankle_L"][1]
    # A periodic inverted pendulum responds to the support centres of the
    # actual shoes. Inverse kinematics keeps both ankles on their belt paths.
    if soles is not None:
        sole = np.asarray(soles, float)
        if sole.ndim != 2 or sole.shape[1] != 3 or not np.isfinite(sole).all():
            raise ValueError("Invalid ground contact geometry.")
        soles = sole
        centres = [float(np.median(sole[sole[:, 0]*sign > 0, 0]))
                   if np.any(sole[:, 0]*sign > 0) else np.nan for sign in (1, -1)]
    else:
        centres = [p['ankle_L'][0], p['ankle_R'][0]]
    sway, _, _, _ = balance(centres, p['pelvis'][1], PERIOD, 1/FPS)
    sway = sway - p['root'][0] + lateral_correction
    lift = -reach*(.004 + .020*np.cos(angle)**2)
    tracks = {}
    feet = {}

    def rotate(name, rx=0., ry=0., rz=0.):
        euler = np.stack(np.broadcast_arrays(rx, ry, rz, phase)[:3], axis=-1)
        tracks[(name, "rotation")] = Rotation.from_euler("xyz", euler).as_quat()

    def smooth(x):
        t = np.clip(x, 0, 1)
        return t*t*(3-2*t)

    rotate("spine_lumbar", .055, -.074*np.cos(angle), -.043*np.sin(angle))
    rotate("neck", -.035, .054*np.cos(angle), .03*np.sin(angle))
    for side, shift in (("L", 0), ("R", .5)):
        cycle = (phase+shift) % 1
        swing = np.clip((cycle-STANCE)/(1-STANCE), 0, 1)
        step = reach*.39
        z = step*(.5+(smooth(swing)-cycle)/STANCE)
        height = .059*reach*np.sin(np.pi*swing)**2
        hip, knee, ankle = [p[j+"_"+side] for j in ("hip","knee","ankle")]
        pitch = np.zeros_like(phase)
        if soles is not None:
            foot = soles[soles[:, 0]*np.sign(ankle[0]) > 0]
            if not len(foot):
                raise ValueError("Missing ground contact geometry for "+side)
            heel, toe = np.array([foot[:, 2].min(), foot[:, 2].max()])-ankle[2]
            # Negative rotation lifts the toe at heel strike. During stance
            # the loaded edge is stationary relative to the moving belt.
            pitch = (-.135*(1-smooth(cycle/HEEL_DOWN))
                     + .19*smooth((cycle-HEEL_RISE)/(STANCE-HEEL_RISE))
                     - .325*smooth((cycle-STANCE)/.33))
            pivot = toe+(heel-toe)*smooth((cycle-STANCE)/.33)
            pivot[cycle < .25] = heel
            height += np.sin(pitch)*pivot + (np.cos(pitch)-1)*ankle[1]
            z += np.sin(pitch)*ankle[1]+(1-np.cos(pitch))*pivot
        u, v = (knee-hip)[1:], (ankle-knee)[1:]
        a, b = np.linalg.norm(u), np.linalg.norm(v)
        dx, dz = ankle[0]-hip[0], ankle[2]-hip[2]+z
        # The roll rotates the constant lateral rest offset along with the
        # sagittal reach. Limit hip height before solving either leg.
        target_x = dx-sway
        if foot_offset is not None:
            target_x = target_x + foot_offset[:, 0 if side == "L" else 1]
        lateral = target_x**2-dx**2
        max_drop = np.sqrt(np.maximum((a+b)**2-dz*dz-lateral, 0))
        lift = np.minimum(lift, max_drop-(hip[1]-ankle[1])+height-.001)
        feet[side] = (cycle, pitch, height, u, v, a, b, dx, dz, hip[1]-ankle[1], target_x)
    tracks[("root", "translation")] = p["root"]+np.column_stack((sway, lift, 0*lift))
    for side, (cycle, pitch, height, u, v, a, b, dx, dz, leg_height, target_x) in feet.items():
        drop = leg_height+lift-height
        dy = np.sqrt(drop*drop+target_x**2-dx**2)
        roll = np.arctan2(target_x, drop)-np.arctan2(dx, dy)
        bend = np.arccos(np.clip((dy*dy+dz*dz-a*a-b*b)/(2*a*b), -1, 1))
        upper = np.arctan2(dz, dy)+np.arctan2(b*np.sin(bend), a+b*np.cos(bend))
        upper_rest = np.arctan2(u[1], -u[0])
        lower_rest = np.arctan2(v[1], -v[0])
        thigh = upper_rest-upper
        shin = bend+lower_rest-upper_rest
        rotate("hip_"+side, thigh, 0, roll)
        rotate("knee_"+side, shin)
        leg = Rotation.from_euler("xz", np.stack([thigh+shin, roll], -1))
        tracks[("ankle_"+side, "rotation")] = (
            leg.inv()*Rotation.from_euler("x", pitch[:, None])).as_quat()
        swing_arm = np.cos(2*np.pi*cycle)
        shoulder = "shoulder_"+side
        arm = p["elbow_"+side]-p[shoulder]
        abduction = np.arctan2(arm[0], -arm[1])
        rotate(shoulder, .22*swing_arm-.04, 0,
               np.clip(.17*np.sign(abduction)-abduction, -.23, .23))
        rotate("elbow_"+side, .056*(1+swing_arm))
    return tracks


def joint_transforms(bones, tracks):
    """World matrices multiplied by inverse binds, in the rig's joint order."""
    worlds = {}
    transforms = []
    for bone in bones:
        name, parent = bone["name"], bone["parent"]
        origin = np.asarray(bone["position"])
        local = np.tile(np.eye(4), (PERIOD, 1, 1))
        local[:, :3, 3] = origin-worlds[parent][1] if parent else tracks[(name,"translation")]
        if (name, "rotation") in tracks:
            local[:, :3, :3] = Rotation.from_quat(tracks[(name, "rotation")]).as_matrix()
        world = worlds[parent][0] @ local if parent else local
        worlds[name] = world, origin
        skin = world.copy()
        skin[:, :3, 3] -= world[:, :3, :3] @ origin
        transforms.append(skin)
    return np.stack(transforms, axis=1)


def balanced_stride(bones, soles):
    """Feed the articulated centre error back through both leg IK chains."""
    p = {b["name"]: np.asarray(b["position"]) for b in bones}
    tracks = stride(bones, soles)
    target = tracks["root", "translation"][:, 0]
    correction = np.zeros_like(target)
    errors = []
    for step in range(6):
        segments = segment_centers(bones, joint_transforms(bones, tracks))
        center = sum(fraction*points for fraction, points in segments.values())
        error = target-center[:, 0]
        errors.append(float(1000*np.max(abs(error))))
        if errors[-1] < .01 or step == 5:
            break
        correction = np.clip(correction+error, -.032, .032)
        tracks = stride(bones, soles, lateral_correction=correction)
    centres = [float(np.median(soles[soles[:, 0]*sign > 0, 0])) for sign in (1, -1)]
    height = p["pelvis"][1]
    mass = 65.*(height/.97)**3
    _, _, _, left = balance(centres, height, PERIOD, 1/FPS)
    ground, loads = reaction_loads(segments, mass, left, 1/FPS)
    info = {"model": "articulated_com_tracking", "mass_prior_kg": float(mass),
            "mass_height_m": float(height), "shoe_centres_x_m": centres,
            "segment_mass_fractions": {k: v[0] for k, v in segments.items()},
            "max_sway_mm": float(1000*np.max(abs(tracks["root", "translation"][:, 0]))),
            "peak_com_error_mm_by_iteration": errors,
            "center_of_mass_m": center[::2].round(7).tolist(),
            "joint_reaction_n": {k: v[::2].round(3).tolist() for k, v in loads.items()},
            "max_lateral_force_n": float(np.max(abs(ground[:, 0]))),
            "min_vertical_force_n": float(ground[:, 1].min()),
            "max_vertical_force_n": float(ground[:, 1].max()),
            "left_peak_load_n": float(np.max(ground[:, 1]*left)),
            "right_peak_load_n": float(np.max(ground[:, 1]*(1-left)))}
    return tracks, info, ground


def disturbed_walk(bones, soles, force, *, feedback=True):
    """Compute a non-looping response using an existing character rig.

    A lateral force time series at 60 Hz drives the centre of pressure of the
    simple balance model. The leg IK tracks the resulting centre-of-mass
    target while shifting swing-foot landings laterally. The
    routine rejects trajectories that cannot be represented by these joint
    limits. It does not write a GLB or alter the default animation.
    """
    sole = np.asarray(soles, dtype=float)
    force = np.asarray(force, dtype=float)
    if force.ndim != 1 or not len(force):
        raise ValueError("The force must be a nonempty one-dimensional array.")
    base, report, _ = balanced_stride(bones, sole)
    model = respond_to_lateral_force(sole, report["mass_height_m"], report["mass_prior_kg"],
                                     force, 1/FPS, count=PERIOD, feedback=feedback)
    nominal = stride(bones, sole)
    nominal_correction = base["root", "translation"][:, 0]-nominal["root", "translation"][:, 0]
    nominal_segments = segment_centers(bones, joint_transforms(bones, base))
    base_center = sum(weight*points for weight, points in nominal_segments.values())
    result = {key: [] for key in base}
    position_errors = []
    bone_map = {bone["name"]: bone for bone in bones}
    for start in range(0, len(force), PERIOD):
        used = min(PERIOD, len(force)-start)
        # The final incomplete block is padded only for the stride IK. It is
        # truncated when returning tracks and measured results.
        offsets = np.zeros(PERIOD)
        offsets[:used] = model["offset_m"][start:start+used]
        placement = np.zeros((PERIOD, 2))
        placement[:used] = model["foot_offset_m"][start:start+used]
        correction = nominal_correction+offsets
        target = base_center[:, 0]+offsets
        for _ in range(7):
            if np.max(np.abs(correction[:used])) > .12:
                raise ValueError("Disturbance exceeds the supported IK range.")
            tracks = stride(bones, sole, lateral_correction=correction, foot_offset=placement)
            center = sum(weight*points for weight, points in
                         segment_centers(bones, joint_transforms(bones, tracks)).values())
            error = target-center[:, 0]
            if np.max(np.abs(error[:used])) < .0001:
                break
            correction += np.where(abs(error) >= .0001, error, 0.)
        if np.max(np.abs(error[:used])) >= .0001:
            raise ValueError("Unable to track the perturbed mass centre.")
        for (name, path), values in tracks.items():
            if path == "rotation":
                euler = Rotation.from_quat(values[:used]).as_euler("xyz", degrees=True)
                limits = np.array([bone_map[name]["limits_deg"][axis] for axis in "xyz"])
                if np.any(euler < limits[:, 0]-1e-6) or np.any(euler > limits[:, 1]+1e-6):
                    raise ValueError("Disturbance exceeds the "+name+" joint limits.")
            result[name, path].append(values[:used])
        position_errors.extend(error[:used].tolist())
    result = {key: np.concatenate(parts) for key, parts in result.items()}
    model["actual_centre_m"] = (np.resize(base_center[:, 0], len(force))
                                + model["offset_m"][:-1]-position_errors)
    model["ik_tracking_error_m"] = np.asarray(position_errors)
    model["limits_checked"] = True
    return result, model


def _activation(name, tracks, bones=None, soles=None, *, reaction=None):
    """Drive garment contact proxies from estimated joint torques and activation."""
    if name == "shell":
        return None
    side = name[-1]
    leg = name.startswith("leg")
    joint = ("knee_" if leg else "elbow_")+side
    angle = Rotation.from_quat(tracks[joint, "rotation"]).as_rotvec()[:, 0]
    if bones is None:
        raise ValueError("The rig is required to estimate muscle loads.")
    p = {b['name']: np.asarray(b['position'], float) for b in bones}
    # A reference mass scales with stature. It is a generator prior, not an
    # estimate of weight from the reference photograph.
    mass = 65.*(p['pelvis'][1]/.97)**3
    if leg:
        centres = [p['ankle_L'][0], p['ankle_R'][0]]
        if soles is not None:
            centres = [np.median(soles[soles[:, 0]*sign > 0, 0]) for sign in (1, -1)]
        _, _, _, left = balance(centres, p['pelvis'][1], PERIOD, 1/FPS)
        share = left if side == 'L' else 1-left
        vertical_acceleration = periodic_derivative(tracks['root', 'translation'][:, 1], 1/FPS, 2)
        vertical = mass*(GRAVITY+vertical_acceleration) if reaction is None else reaction[:, 1]
        ground = np.maximum(vertical, 0)*share
        matrices = joint_transforms(bones, tracks)
        indices = {b['name']: i for i, b in enumerate(bones)}

        def posed(name, point):
            m = matrices[:, indices[name]]
            return np.einsum('tij,j->ti', m[:, :3, :3], point)+m[:, :3, 3]

        ankle, knee = 'ankle_'+side, 'knee_'+side
        ankle_pos, knee_pos = posed(ankle, p[ankle]), posed(knee, p[knee])
        foot = soles[soles[:, 0]*np.sign(p[ankle][0]) > 0] if soles is not None else None
        heel, toe = ((foot[:, 2].min(), foot[:, 2].max()) if foot is not None else
                     (p[ankle][2]-.055, p[ankle][2]+.14))
        h = posed(ankle, np.array([p[ankle][0], 0., heel]))
        t = posed(ankle, np.array([p[ankle][0], 0., toe]))
        cycle = (np.arange(PERIOD)/PERIOD + (0 if side == "L" else .5)) % 1
        contact = h + forefoot_share(cycle)[:, None]*(t-h)
        # Vertical reaction moment about knee and ankle in the sagittal
        # plane. The moment arms and force are SI units, but this simplified
        # model approximates the shin as a uniform rod. It omits antagonist
        # activity, tendon forces and the coupled motion of other segments.
        shin_length = np.linalg.norm(p[ankle]-p[knee])
        shin_inertia = .0465*mass*shin_length**2/3
        angular_acceleration = periodic_derivative(angle, 1/FPS, 2)
        knee_torque = np.abs(ground*(contact[:, 2]-knee_pos[:, 2]) + shin_inertia*angular_acceleration)
        ankle_torque = ground*np.abs(contact[:, 2]-ankle_pos[:, 2])
        upper = muscle_activation(knee_torque, mass*GRAVITY*.09, 1/FPS)
        lower = muscle_activation(ankle_torque, mass*GRAVITY*.08, 1/FPS)
    else:
        length = np.linalg.norm(p['wrist_'+side]-p['elbow_'+side])
        inertia = .016*mass*length*length/3
        shoulder_angle = Rotation.from_quat(tracks['shoulder_'+side, 'rotation']).as_euler('xyz')[:, 0]
        total_angle = angle+shoulder_angle
        angular_acceleration = periodic_derivative(total_angle, 1/FPS, 2)
        torque = inertia*angular_acceleration + .016*mass*GRAVITY*length*.5*np.sin(total_angle)
        upper = muscle_activation(np.maximum(torque, 0), mass*GRAVITY*.002, 1/FPS)
        lower = muscle_activation(np.maximum(-torque, 0), mass*GRAVITY*.002, 1/FPS)
    return np.tile(upper, 2), np.tile(lower, 2)


def _inhale(shell, rows, cols):
    """A small thoracic expansion fading to zero at the hem and collar."""
    grid = shell.reshape(rows, cols, 3)
    y = grid[:, :, 1].mean(axis=1, keepdims=True)
    t = (y-y.min())/max(float(np.ptp(y)), 1e-6)
    radial = grid-grid.mean(axis=1, keepdims=True)
    radial[..., 1] = 0
    radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1e-8)
    envelope = np.exp(-((t-.57)/.195)**2)*np.sin(np.pi*t)
    front = np.clip(.5+.5*radial[..., 2], 0, 1)
    result = radial*(envelope*(.001+.003*front))[..., None]
    result[..., 1] = .0013*envelope*front
    return result.reshape(-1, 3)


def _breath_weights(count):
    return .5-.5*np.cos(2*np.pi*np.arange(count)/count)


def bake_motion(vertices, joints, weights, rig):
    """Pre-roll one cycle. Return standard glTF morphs, joint tracks and diagnostics."""
    bones = rig["bones"]
    soles = vertices[vertices[:, 1] < 1e-5]
    tracks, balance_info, reaction = balanced_stride(bones, soles)
    activation = {}
    transforms = joint_transforms(bones, tracks)
    def blend(ids):
        mats = sum(transforms[:, joints[ids, k]]*weights[ids, k][None, ..., None, None]
                   for k in range(4))
        return np.concatenate([mats, mats])
    frames = np.zeros((PERIOD//2, len(vertices), 3), dtype=np.float32)
    inhale = np.zeros_like(frames[0])
    reports = {}
    panels = {}
    ranges = {}
    for desc in rig["panels"]:
        name, start, rows, cols = desc
        reports[name] = {}
        drive = _activation(name, tracks, bones, soles, reaction=reaction)
        if drive is not None:
            groups = ("quadriceps", "gastrocnemius") if name.startswith("leg") else ("biceps", "triceps")
            for group, curve in zip(groups, drive):
                activation[group+"_"+name[-1]] = curve[:PERIOD:2].round(7).tolist()
        pattern, offsets = drape_motion(vertices, desc, blend, 1/FPS,
                                         activation=drive, report=reports[name],
                                         body_fat=rig.get("body_fat", .2))
        panels[name] = pattern
        stop = start+rows*cols
        frames[:, start:stop] = offsets[PERIOD::2]
        if name == "shell":
            inhale[start:stop] = _inhale(vertices[start:stop], rows, cols)
        ranges[name] = [[start, stop]]
    # Interpolate the same shell deformation onto zipper parts and stitching.
    start, stop = ranges["shell"][0]
    tree = cKDTree(vertices[start:stop])
    trim = np.concatenate([np.arange(a,b) for a,b in rig["hardware"]])
    distance, indices = tree.query(vertices[trim], k=4)
    factor = 1/np.maximum(distance, .0001)**2
    factor /= factor.sum(axis=1, keepdims=True)
    for k in range(4):
        frames[:, trim] += frames[:, start+indices[:, k]]*factor[None, :, k, None]
        inhale[trim] += inhale[start+indices[:, k]]*factor[:, k, None]

    tail = rig["ponytail"]
    if tail:
        from img_sculptor.anatomy.head import _template
        from scipy.interpolate import PchipInterpolator
        coarse_guide = np.asarray(tail[0][2])[2:]
        guide = PchipInterpolator(np.linspace(0, 1, len(coarse_guide)), coarse_guide, axis=0)(
            np.linspace(0, 1, 17))
        head = transforms[:, next(i for i,b in enumerate(bones) if b["name"] == "head")]
        # Use the anatomical head vertices rather than the hair to size the
        # collision proxy. It is deliberately inset to preserve the hairline.
        head_start = next((rig["surface_bindings"][i-1][0] if i else 0)
                          for i, (_, name) in enumerate(rig["surface_bindings"]) if name == "head")
        topology = "smooth" if rig["head_topology"] == "hm08_smooth" else "base"
        skull = vertices[head_start:head_start+len(_template()[topology])]
        lo, hi = skull.min(axis=0), skull.max(axis=0)
        center = .5*(lo+hi)
        radii = (hi-lo)*np.array([.44, .46, .42])
        guides = [guide]
        if len(tail) > 1:
            first, end, _ = tail[1]
            # Every station from the tie to the tip gets a guide particle.
            # The remaining seven stations stay attached to the scalp.
            fibers = vertices[first:end].reshape(-1, 24, 4, 3)
            strand_guides = fibers.mean(axis=2)[:, 7:]
            guides.extend(strand_guides)
        guides = np.asarray(guides)
        fiber_contact = {}
        simulated = simulate_grouped_guides(
            guides, np.concatenate([head, head]), 1/FPS,
            head_center=center, head_radii=radii, forward_limit=.010,
            fiber_radius=.00045, contact_stats=fiber_contact)[PERIOD::2]
        local = np.einsum('tgpi,tij->tgpj',
                          simulated-head[::2, None, None, :3, 3], head[::2, :3, :3])
        ranges["ponytail"] = []
        first, end, _ = tail[0]
        ranges["ponytail"].append([first, end])
        for f, path in enumerate(local[:, 0]):
            frames[f, first:end] = deform_tail_vertices(vertices[first:end], guide, path)-vertices[first:end]
        if len(tail) > 1:
            first, end, _ = tail[1]
            ranges["ponytail"].append([first, end])
            # Map guide displacement to each station, preserving the tube's
            # tapered four-vertex section and its stationary root.
            for f in range(len(local)):
                field = np.zeros((len(fibers), 24, 3))
                field[:, 7:] = local[f, 1:]-strand_guides
                frames[f, first:end] = np.broadcast_to(field[:, :, None, :], fibers.shape).reshape(-1,3)
    if not np.isfinite(frames).all() or not np.isfinite(inhale).all():
        raise ValueError("Nonfinite cloth or hair displacement.")
    info = {"clip": CLIP, "fps": FPS//2, "solver_hz": FPS, "gravity_m_s2": 9.81,
            "duration_s": PERIOD*STRIDES_PER_BREATH/FPS, "ranges": ranges, "peak_motion_mm": {},
            "strides": STRIDES_PER_BREATH, "garments": reports,
            "ponytail_guides": len(guides) if tail else 0,
            "fiber_contact": fiber_contact if tail else {},
            "inhale_mm": float(1000*np.linalg.norm(inhale, axis=1).max()),
            "balance": balance_info, "muscle_activation": activation}
    for key, spans in ranges.items():
        info["peak_motion_mm"][key] = max(
            float(1000*np.linalg.norm(frames[:, a:b]-frames[:1, a:b], axis=-1).max())
            for a,b in spans)
    rig["dynamics"] = info
    rig["flat_panels_m"] = panels
    return {k:v[::2] for k,v in tracks.items()}, frames, inhale


def append_clip(doc, buf, mesh, skin_node, bone_nodes, motion, rig):
    """Export the same looping sample times for all joint and weight tracks."""
    from img_sculptor.pipeline.glb_skinner import _append_bin
    tracks, frames, inhale = motion
    def accessor(data, kind, *, limits=False, vertex=False):
        arr = np.ascontiguousarray(data, dtype="<f4")
        view = _append_bin(doc, buf, arr.tobytes(), target=34962 if vertex else None)
        item = {"bufferView": view, "type": kind, "count": len(arr), "componentType": 5126}
        if limits:
            item.update(min=np.atleast_1d(arr.min(axis=0)).tolist(),
                        max=np.atleast_1d(arr.max(axis=0)).tolist())
        doc["accessors"].append(item)
        return len(doc["accessors"])-1

    initial = len(mesh["weights"])
    for i, delta in enumerate([*frames, inhale]):
        target = {"POSITION": accessor(delta, "VEC3", limits=True, vertex=True)}
        # The head and body draws share the same POSITION and ordered targets.
        mesh["primitives"][0]["targets"].append(target)
        mesh["extras"]["targetNames"].append("inhale" if i == len(frames) else f"secondary_{i:02d}")
        mesh["weights"].append(0.)
    for prim in mesh["primitives"][1:]:
        prim["targets"] = mesh["primitives"][0]["targets"]
    # Reuse the same displacement targets across three strides. Only the
    # weights and joint samples repeat, keeping the GLB size nearly constant.
    samples = len(frames)*STRIDES_PER_BREATH
    t = np.arange(samples+1)*2/FPS
    timeline = accessor(t, "SCALAR", limits=True)
    anim = {"name": CLIP, "channels": [], "samplers": []}
    def channel(node, path, arr, kind):
        values = np.concatenate([arr, arr[:1]])
        if kind == "SCALAR":
            values = values.ravel()
        idx = accessor(values, kind)
        anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": node, "path": path}})
        anim["samplers"].append({"input": timeline, "interpolation": "LINEAR", "output": idx})
    for (bone, path), arr in tracks.items():
        channel(bone_nodes[bone], path, np.tile(arr, (STRIDES_PER_BREATH, 1)), "VEC4" if path == "rotation" else "VEC3")
    control = np.zeros((samples, len(mesh["weights"])))
    control[:, initial:-1] = np.tile(np.eye(len(frames)), (STRIDES_PER_BREATH, 1))
    control[:, -1] = _breath_weights(samples)
    # A brief blink, independent of the physical secondary-motion weights.
    blink = mesh["extras"]["targetNames"].index("blink")
    control[:, blink] = np.exp(-((t[:-1]-.40)/.046)**2)
    channel(skin_node, "weights", control, "SCALAR")
    if "anatomy_bindings" in rig:
        from img_sculptor.pipeline.glb_skinner import _read_accessor
        index = next(i for i, node in enumerate(doc["nodes"]) if node.get("name") == "muscles")
        muscle = doc["meshes"][doc["nodes"][index]["mesh"]]
        primitive, = muscle["primitives"]
        points = _read_accessor(doc, buf, primitive["attributes"]["POSITION"])
        curves = rig["dynamics"]["muscle_activation"]
        muscle["extras"] = {"targetNames": list(curves)}
        muscle["weights"] = [0.]*len(curves)
        primitive["targets"] = []
        for delta in contraction_shapes(points, rig["anatomy_bindings"]["muscles"], curves):
            primitive["targets"].append({"POSITION": accessor(delta, "VEC3", limits=True, vertex=True)})
        channel(index, "weights", np.tile(np.array(list(curves.values())).T, (STRIDES_PER_BREATH, 1)), "SCALAR")
    doc["animations"].append(anim)


def contraction_shapes(points, bindings, curves):
    """Shorten the middle of a muscle and widen it, leaving tendons fixed."""
    fields = {name: np.zeros_like(points) for name in curves}
    start = 0
    for stop, joint, group in bindings:
        key = group+"_"+joint[-1]
        if key in fields:
            # The last two vertices cap the spindle at its attachments.
            belly = points[start:stop-2]
            a, b = points[stop-2:stop]
            axis = b-a
            t = np.clip((belly-a)@axis/(axis@axis), 0., 1.)[:, None]
            radial = belly-a-t*axis
            envelope = np.sin(np.pi*t)**2
            fields[key][start:stop-2] = envelope*(.075*radial+.13*(.5-t)*axis)
        start = stop
    return fields.values()



def check_clip(doc, binary, surface, rig):
    """Verify the optional clip's exported channels and replay its secondary keys."""
    from img_sculptor.pipeline.glb_skinner import _read_accessor
    clips = [anim for anim in doc.get("animations", []) if anim["name"] == CLIP]
    if len(clips) != 1:
        raise ValueError("Missing or duplicate dynamics clip.")
    anim = clips[0]
    body = surface["primitives"][0]
    count = doc["accessors"][body["attributes"]["POSITION"]]["count"]
    n = PERIOD//2
    names = ["blink", "jaw_open", "smile", "brow_furrow"]+[f"secondary_{i:02d}" for i in range(n)]
    # Earlier packages contain a single stride without breathing.
    strides = rig["dynamics"].get("strides", 1)
    if strides not in (1, STRIDES_PER_BREATH):
        raise ValueError("Invalid stride count.")
    if strides > 1:
        names.append("inhale")
    samples = n*strides
    if (surface["extras"]["targetNames"] != names or len(surface["weights"]) != len(names)
            or len(body["targets"]) != len(names)):
        raise ValueError("Missing or invalid motion targets.")
    joints = ["spine_lumbar", "neck"]
    joints += [f"{name}_{side}" for side in ("L", "R")
               for name in ("hip", "knee", "ankle", "shoulder", "elbow")]
    expected = {("joint_"+name, "rotation") for name in joints}
    expected.add(("joint_root", "translation"))
    expected.add(("skin", "weights"))
    if "anatomy_bindings" in rig:
        expected.add(("muscles", "weights"))
    for ch in anim["channels"]:
        target = ch["target"]
        key = doc["nodes"][target["node"]]["name"], target["path"]
        if key not in expected:
            raise ValueError("Unexpected animation channel.")
        expected.remove(key)
        sampler = anim["samplers"][ch["sampler"]]
        time = _read_accessor(doc, binary, sampler["input"])
        arr = _read_accessor(doc, binary, sampler["output"])
        if time.shape != (samples+1,) or not np.allclose(time, np.arange(samples+1)*2/FPS):
            raise ValueError("Invalid animation timeline.")
        if key == ("muscles", "weights"):
            curves = rig["dynamics"]["muscle_activation"]
            muscle = doc["meshes"][doc["nodes"][target["node"]]["mesh"]]
            prim, = muscle["primitives"]
            controls = muscle["extras"]["targetNames"]
            arr = arr.reshape(samples+1, len(controls))
            if (len(controls) != 8 or set(controls) != set(curves) or len(prim["targets"]) != len(controls)
                    or not np.allclose(arr[:-1], np.tile(np.array([curves[k] for k in controls]).T, (strides, 1)))
                    or np.any((arr < 0) | (arr > 1))):
                raise ValueError("Invalid muscle activation.")
            for shape in prim["targets"]:
                field = _read_accessor(doc, binary, shape["POSITION"])
                if not np.isfinite(field).all() or np.max(abs(field)) < 1e-6:
                    raise ValueError("Missing muscle contraction.")
        elif key[1] == "weights":
            arr = arr.reshape(samples+1, len(names))
            if strides > 1 and not np.allclose(arr[:-1, -1], _breath_weights(samples)):
                raise ValueError("Invalid breathing track.")
            if not np.array_equal(arr[:-1, 4:4+n], np.tile(np.eye(n), (strides, 1))):
                raise ValueError("Animation weights do not select the baked frames.")
        elif (arr.shape != (samples+1, 4 if key[1] == "rotation" else 3)
              or (key[1] == "rotation" and not np.allclose(np.linalg.norm(arr, axis=1), 1., atol=1e-5))):
            raise ValueError("Invalid joint transform.")
        if not np.isfinite(arr).all() or not np.array_equal(arr[0], arr[-1]):
            raise ValueError("Invalid looping animation.")
    if expected:
        raise ValueError("Incomplete animation channels.")
    ranges = rig["dynamics"]["ranges"]
    if set(ranges) != {"shell", "sleeve_L", "sleeve_R", "leg_L", "leg_R", "ponytail"}:
        raise ValueError("Missing motion region.")
    peaks = dict.fromkeys(ranges, 0.)
    for i, target in enumerate(body["targets"][4:]):
        delta = _read_accessor(doc, binary, target["POSITION"])
        if delta.shape != (count, 3) or not np.isfinite(delta).all():
            raise ValueError("Invalid motion displacement.")
        if i == n:
            a, b = ranges["shell"][0]
            if not np.any(np.linalg.norm(delta[a:b], axis=1) > 1e-6):
                raise ValueError("Static breathing target.")
            continue
        if i == 0:
            first = delta
        for key, spans in ranges.items():
            if not 1 <= len(spans) <= 2:
                raise ValueError("Invalid motion region count.")
            for a, b in spans:
                if not 0 <= a < b <= count:
                    raise ValueError("Invalid motion region bounds.")
                peaks[key] = max(peaks[key], float(np.linalg.norm(delta[a:b]-first[a:b], axis=1).max()))
    if min(peaks.values()) <= 1e-6:
        raise ValueError("Static secondary motion in the dynamics clip.")
    return {k:round(1000*v, 3) for k,v in peaks.items()}

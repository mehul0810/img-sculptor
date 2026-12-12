"""Procedural 3D human skeletal anatomy layer."""

from __future__ import annotations

import numpy as np
import trimesh

from img_sculptor.anatomy.proportions import AnatomicalLandmarks


def _bone_capsule(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, sections: int = 12) -> trimesh.Trimesh:
    """Create an anatomically tapered long bone between two 3D joint centers."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return trimesh.creation.icosphere(subdivisions=1, radius=r0)

    # Build tapered cylinder along Z then align to p1 - p0
    rings = 5
    z_vals = np.linspace(0.0, length, rings)
    # Epiphyses (ends) are slightly wider than diaphysis (shaft)
    radii = np.array([
        r0 * 1.15,
        r0 * 0.78,
        (r0 + r1) * 0.36,
        r1 * 0.78,
        r1 * 1.15,
    ])
    theta = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    verts = []
    for z, rad in zip(z_vals, radii):
        for t in theta:
            verts.append([rad * np.cos(t), rad * np.sin(t), z])
    # End caps
    verts.append([0.0, 0.0, -r0 * 0.35])
    verts.append([0.0, 0.0, length + r1 * 0.35])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    for r in range(rings - 1):
        for s in range(sections):
            s_next = (s + 1) % sections
            a = r * sections + s
            b = r * sections + s_next
            c = (r + 1) * sections + s_next
            d = (r + 1) * sections + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    bottom_idx = rings * sections
    top_idx = rings * sections + 1
    for s in range(sections):
        s_next = (s + 1) % sections
        faces.append([bottom_idx, s_next, s])
        base = (rings - 1) * sections
        faces.append([top_idx, base + s, base + s_next])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    rot = trimesh.geometry.align_vectors([0, 0, 1], vec / length)
    mesh.apply_transform(rot)
    mesh.apply_translation(p0)
    return mesh


def _ellipsoid(center: np.ndarray, radii: tuple[float, float, float], subdivisions: int = 2) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    m.vertices *= np.array(radii, dtype=np.float64)
    m.apply_translation(center)
    return m


def build_skeleton_mesh(lm: AnatomicalLandmarks, *, atlas=False) -> trimesh.Trimesh:
    """Closed skeletal guides in the same coordinate frame as the clothing.

    Component ranges refer to the original POSITION order. Each piece follows
    a single joint so that skinning cannot shorten a shaft during flexion.
    """
    from img_sculptor.anatomy.hands import hand_skeleton
    from img_sculptor.anatomy.skin_envelope import _loft_tube

    parts, bindings = [], []
    j = {k: np.asarray(v) for k, v in lm.joints.items()}
    h = lm.total_height
    unit = h / 1.75

    def add(joint, label, mesh):
        stop = (bindings[-1][0] if bindings else 0) + len(mesh.vertices)
        bindings.append([stop, joint, label])
        parts.append(mesh)

    def shaft(joint, label, a, b, start, end):
        add(joint, label, _bone_capsule(a, b, unit*start, unit*end, 10))

    def oval(joint, label, center, radii):
        add(joint, label, _ellipsoid(center, np.array(radii), 2))

    # Vault, orbital margins and lower jaw. Leave space in front of the skull
    # for the eyes, nose and soft tissue of the overlying head template.
    w, d, hh = lm.head_width, lm.head_depth, lm.head_height
    oval("head", "vault", [0, lm.y_eye+.10*hh, -.061*d], (.416*w, .334*hh, .427*d))
    oval("head", "maxilla", [0, lm.y_chin+.379*hh, .297*d], (.238*w, .038*hh, .101*d))
    oval("head", "chin", [0, lm.y_chin+.064*hh, .363*d], (.135*w, .030*hh, .057*d))
    shaft("head", "nasal_bridge", np.array([0., lm.y_eye+.025*hh, .316*d]),
          np.array([0., lm.y_eye-.127*hh, .353*d]), .007, .009)
    for sign in (1, -1):
        socket = np.linspace(0, 2*np.pi, 13)
        path = np.column_stack((sign*w*(.207+.144*np.cos(socket)),
                                lm.y_eye+hh*(.098*np.sin(socket)-.034),
                                d*(.276-.042*np.cos(socket))))
        for a, b in zip(path, path[1:]):
            shaft("head", "orbital_rim", a, b, .0042, .0042)
        jaw = np.array([sign*.278*w, lm.y_chin+.20*hh, .245*d])
        shaft("head", "mandible", jaw, np.array([sign*.112*w, lm.y_chin+.068*hh, .374*d]), .006, .007)
        shaft("head", "ramus", jaw, jaw+[0, .22*hh, -.087*d], .007, .008)
        shaft("head", "zygoma", jaw+[0, .18*hh, -.04*d],
              np.array([sign*.195*w, lm.y_eye-.125*hh, .245*d]), .008, .007)

    # A lordotic lumbar section, posterior thoracic arc and cervical return.
    lumbar = j["spine_lumbar"][1]
    thoracic = lm.y_chest - .054*h
    base = lm.y_neck_base
    levels = np.r_[np.linspace(j["pelvis"][1]+.012*h, thoracic, 5, endpoint=False),
                   np.linspace(thoracic, base, 12, endpoint=False),
                   np.linspace(base, lm.y_eye-.11*hh, 7)]
    z = np.interp(levels, [levels[0], lumbar+.018*h, thoracic, lm.y_chest+.035*h,
                           base, levels[-1]], [-.027, -.016, -.028, -.039, -.019, -.011])*h
    x = np.interp(levels, [j["pelvis"][1], lumbar, lm.y_chest], [j["pelvis"][0], j["spine_lumbar"][0], 0])
    vertebrae = np.column_stack((x, levels, z))
    spacing = np.gradient(levels)
    for i, center in enumerate(vertebrae):
        joint = "spine_lumbar" if i < 5 else "spine_thoracic" if i < 17 else "neck"
        r = unit * (.021 - .010*i/23)
        dy = spacing[i]
        oval(joint, "vertebra", center, (r, .51*dy, .82*r))
        shaft(joint, "spinous_process", center, center+[0, -.23*dy, -1.34*r], .008, .004)
    oval("pelvis", "sacrum", j["pelvis"]+[0, 0, -.027*h], (.023*h, .035*h, .014*h))

    # Ribs are oblique open arcs. Only the upper seven pairs approach the
    # sternum directly. The lower arcs shorten into floating ends.
    sternum_z = .36*lm.depth_chest
    shaft("spine_thoracic", "sternum", np.array([0., base-.033*h, sternum_z*.86]),
          np.array([0., lm.y_chest-.022*h, sternum_z]), .015, .011)
    theta = np.arange(8)*np.pi/4
    for sign, side in ((1, "L"), (-1, "R")):
        for i, origin in enumerate(vertebrae[5:17][::-1]):
            u = i/11
            width = lm.half_chest*(.43+.34*np.sin(np.pi*(.92*u+.01)))
            angle = np.linspace(.03, np.pi - (0., .20, .45, .70, 1.46, 1.92)[max(0, i-6)], 23)
            front = sternum_z*(.85+.15*np.sin(np.pi*u))
            y = origin[1]-h*(.011+.022*u)*(1-np.cos(angle))*.5
            center = np.column_stack((origin[0]+sign*width*np.sin(angle), y,
                                      origin[2]+(front-origin[2])*(1-np.cos(angle))*.5))
            radial = np.column_stack((sign*np.sin(angle), np.zeros(len(y)), -np.cos(angle)))
            rings = (center[:, None] + radial[:, None]*np.cos(theta)[None, :, None]*.0023*h
                     + np.sin(theta)[None, :, None]*np.array([0, .0037*h, 0]))
            add("spine_thoracic", "rib_"+side, _loft_tube(rings)[0])

        sh, el, wr, hp, kn, ak = (j[k+"_"+side] for k in
                                  ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        clavicle, arm, fore, hand, thigh, shin, foot = (
            k+"_"+side for k in ("clavicle", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        shaft(clavicle, "clavicle", np.array([sign*.006*h, base-.031*h, .85*sternum_z]),
              sh+[-sign*.019*h, -.009*h, 0], .009, .010)
        scapula = sh*np.array([.485, 1., 0.])+[0, -.035*h, -.213*lm.depth_chest]
        oval(clavicle, "scapula", scapula, (.164*lm.half_shoulder, .032*h, .005*h))
        shaft(clavicle, "acromion", scapula+[0, .019*h, 0],
              sh+[-sign*.018*h, -.009*h, .007*h], .010, .009)
        # Fan the iliac wing from the hip socket back toward the sacrum.
        wing = np.array([[.0, .004, .00, .010, .013],
                         [-.04, .022, -.009, .019, .022],
                         [-.05, .038, -.014, .032, .029],
                         [-.09, .057, -.016, .036, .029],
                         [-.02, .071, -.020, .030, .021],
                         [.025, .078, -.024, .018, .014]])
        phase = np.arange(20)*np.pi/10
        rings = [hp + np.column_stack((sign*(cx*lm.half_hip+h*rx*np.cos(phase)),
                                       h*(y+.006*np.cos(phase)), h*(cz+rz*np.sin(phase))))
                 for cx, y, cz, rx, rz in wing]
        add("pelvis", "ilium", _loft_tube(rings)[0])
        shaft("pelvis", "sacroiliac_bridge", hp+[-sign*.017*h, .038*h, -.025*h],
              j["pelvis"]+[0, .014*h, -.027*h], .019, .023)
        pubis = np.array([j["pelvis"][0], lm.y_hip-.015*h, .032*h])
        ischium = hp+[0, -.024*h, -.015*h]
        shaft("pelvis", "ischium", hp, ischium, .026, .016)
        shaft("pelvis", "inferior_ramus", ischium, pubis, .014, .010)
        shaft("pelvis", "superior_ramus", hp+[0, .016*h, 0], pubis, .018, .012)
        socket = sh+np.array([-sign*.006, -.019, 0])*h
        shaft(arm, "humerus", socket, el, .017, .018)
        oval(arm, "humeral_head", socket, (.010*h,)*3)
        for direction, name in ((1, "radius"), (-1, "ulna")):
            offset = np.array([0, 0, direction*.006*h])
            shaft(fore, name, el+offset*.72, wr+offset, .008, .007)

        # Use the same hand-space warp as the closed hand surface.
        for label, mesh in hand_skeleton(wr, el, h, side):
            add(hand, label, mesh)

        trochanter = hp+[sign*.012*h, -.021*h, -.003*h]
        shaft(thigh, "femoral_neck", hp, trochanter, .022, .017)
        shaft(thigh, "femur", trochanter, kn, .021, .022)
        oval(shin, "patella", kn+[0, 0, .020*h], (.011*h, .014*h, .006*h))
        shaft(shin, "tibia", kn, ak, .023, .014)
        offset = np.array([sign*.015*h, 0, -.004*h])
        shaft(shin, "fibula", kn+offset+[0, -.019*h, 0], ak+.72*offset, .009, .008)
        heel = ak+[0, -.024*h, -.012*h]
        shaft(foot, "hindfoot", ak, heel, .017, .018)
        for k in range(5):
            toe = ak+[sign*(k-2)*.008*h, -.026*h, (.068-.003*k)*h]
            shaft(foot, "metatarsal", heel, toe, .007, .005)
            shaft(foot, "toe", toe, toe+[0, -.002*h, (.022-.002*k)*h], .005, .004)

    if atlas:
        from img_sculptor.anatomy.atlas_bones import fit_bones
        return fit_bones(lm, parts, bindings)
    combined = trimesh.util.concatenate(parts)
    combined.metadata["anatomy_bindings"] = bindings
    return combined

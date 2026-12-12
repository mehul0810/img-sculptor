"""Procedural 3D superficial human musculature layer."""

from __future__ import annotations

import numpy as np
import trimesh

from img_sculptor.anatomy.proportions import AnatomicalLandmarks
from img_sculptor.core.schemas import AnatomyGenome


def _muscle_belly(
    p0: np.ndarray,
    p1: np.ndarray,
    rx: float,
    rz: float,
    sections: int = 14,
) -> trimesh.Trimesh:
    """Create a spindle-shaped muscle belly between origin p0 and insertion p1."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return trimesh.creation.icosphere(subdivisions=1, radius=max(rx, rz))

    rings = 13
    z_vals = np.linspace(0.0, length, rings)
    t_vals = np.linspace(0.0, 1.0, rings)
    # Smooth anatomical spindle profile (tendon -> belly -> tendon)
    profile = np.sin(np.pi * t_vals) ** 0.75 * 0.88 + 0.12
    theta = np.linspace(0, 2 * np.pi, sections, endpoint=False)

    verts = []
    for z, p in zip(z_vals, profile):
        for th in theta:
            verts.append([rx * p * np.cos(th), rz * p * np.sin(th), z])
    verts.append([0.0, 0.0, -0.005])
    verts.append([0.0, 0.0, length + 0.005])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    for r in range(rings - 1):
        for s in range(sections):
            sn = (s + 1) % sections
            a = r * sections + s
            b = r * sections + sn
            c = (r + 1) * sections + sn
            d = (r + 1) * sections + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    bot = rings * sections
    top = rings * sections + 1
    for s in range(sections):
        sn = (s + 1) % sections
        faces.append([bot, sn, s])
        base = (rings - 1) * sections
        faces.append([top, base + s, base + sn])

    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    # Keep the broad direction in the frontal plane for sheet muscles.
    axis = vec/length
    wide = np.cross(axis, [0., 0., 1.])
    if np.linalg.norm(wide) < 1e-6:
        wide = np.cross(axis, [0., 1., 0.])
    wide /= np.linalg.norm(wide)
    m.vertices = verts @ np.array([wide, np.cross(axis, wide), axis])
    m.apply_translation(p0)
    return m


def _fitted_belly(path, start, end, width, depth):
    """Follow a resting path within the segment that owns this rigid guide.

    A distal tendon crossing the knee cannot follow two bones on this rig.
    Terminate it at the joint and retain the in-segment guide points. Scale
    transverse offsets to leave room inside the fitted soft tissue.
    """
    axis = end-start
    t = (path-start) @ axis / (axis @ axis)
    offsets = path-start-t[:, None]*axis
    # A few patellar points turn back slightly along the limb axis.
    order = t.argsort()
    samples = np.linspace(max(.01, t.min()), min(.99, t.max()), 13)
    centers = start + samples[:, None]*axis + .68*np.column_stack([
        np.interp(samples, t[order], component[order]) for component in offsets.T
    ])
    mesh = _muscle_belly(centers[0], centers[-1], width, depth)
    rings = mesh.vertices[:-2].reshape(len(samples), -1, 3)
    rings += (centers-np.linspace(centers[0], centers[-1], len(samples)))[:, None]
    return mesh


def build_musculature_mesh(lm: AnatomicalLandmarks, genome: AnatomyGenome, *,
                           atlas: bool = False) -> trimesh.Trimesh:
    """Build superficial human muscle groups scaled by muscle_mass & definition."""
    parts: list[trimesh.Trimesh] = []
    j = {k: np.array(v, dtype=np.float64) for k, v in lm.joints.items()}
    h = lm.total_height
    scale = h/1.75 * (.73 + .52*genome.muscle_mass)
    bindings = []

    def bind(label, joint, mesh):
        parts.append(mesh)
        stop = (bindings[-1][0] if bindings else 0) + len(mesh.vertices)
        bindings.append([stop, joint, label])

    def add(label, joint, a, b, width, depth):
        bind(label, joint, _muscle_belly(a, b, width*scale, depth*scale))

    for sign, side in ((1., "L"), (-1., "R")):
        sh, el, wr, hp, kn, ak = (j[k+"_"+side] for k in
                                  ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        arm, fore, thigh, shin = (k+"_"+side for k in ("shoulder", "elbow", "hip", "knee"))
        lateral = np.array([sign, 0, 0])*h
        front = np.array([0., 0., h])
        up = np.array([0., h, 0.])
        chest = np.array([0., lm.y_chest, 0.])
        waist = j["spine_lumbar"]
        # Shoulder insertions sit below the upper edge of the garment.
        socket = sh-.018*up-.009*lateral
        add("pectoralis", "spine_thoracic", chest+.007*lateral+.38*lm.depth_chest/h*front,
            socket-.012*up+.034*front-.024*lateral, .041, .016)
        add("clavicular_pectoralis", "spine_thoracic", chest+.012*lateral+.058*up+.038*front,
            socket-.012*up+.031*front-.023*lateral, .032, .014)
        add("sternocleidomastoid", "neck", j["neck"]+.012*lateral+.015*front,
            j["head"]+.019*lateral-.031*up-.016*front, .010, .009)
        add("deltoid", arm, socket+.007*up, sh*.57+el*.43, .035, .032)
        add("biceps", arm, sh*.91+el*.09+.011*front, el+.009*front, .026, .025)
        add("triceps", arm, socket-.009*front, el-.009*front, .026, .021)
        add("flexors", fore, el+.006*front, wr+.003*front, .024, .016)
        add("extensors", fore, el-.008*front, wr-.004*front, .022, .016)
        add("trapezius", "spine_thoracic", j["neck"]-.013*front-.007*up, socket-.011*front-.006*lateral, .019, .014)
        add("latissimus", "spine_thoracic", waist+.017*lateral-.025*front,
            sh-.058*up-.033*front-.037*lateral, .038, .017)
        add("oblique", "spine_lumbar", waist+.54*lm.half_waist/h*lateral+.025*front-.051*up,
            chest+.52*lm.half_chest/h*lateral+.028*front, .047, .026)
        add("erector_spinae", "spine_lumbar", j["pelvis"]+.017*lateral-.03*front,
            chest+.019*lateral-.044*front, .019, .020)
        add("lower_abdomen", "pelvis", j["pelvis"]+.012*lateral+.036*front-.026*up,
            waist+.016*lateral+.042*front+.006*up, .033, .015)
        add("gluteus_medius", "pelvis", j["pelvis"]+.024*lateral+.041*up-.017*front,
            hp+.024*lateral-.013*up, .040, .039)
        for seg in range(4):
            a = waist+(chest-waist)*(seg/4)+.016*lateral+.42*lm.depth_waist/h*front
            add("rectus_abdominis", "spine_lumbar", a, a+.24*(chest-waist), .026, .016)
        add("gluteus", "pelvis", j["pelvis"]+.02*lateral-.028*front,
            hp+.014*lateral-.031*up-.028*front, .055, .042)
        if atlas:
            from img_sculptor.anatomy.muscle_paths import paths
            fitted = paths(lm, side)
            # Keep the proximal guide near the hip on the flexing upper thigh.
            fitted["recfem"][0] = hp-.008*front + .23*(fitted["recfem"][0]-hp)
            # Use the femoral axis as a deep guide between the pelvis and
            # patella. A straight line here can emerge through the trousers
            # when the hip flexes, especially on the forward swing.
            fitted["recfem"] = np.insert(fitted["recfem"], 1, hp*.58+kn*.42+.002*front, axis=0)
            for key, label, width, depth in (
                ("recfem", "quadriceps", .021, .018),
                ("vaslat", "vastus_lateralis", .022, .019),
                ("vasmed", "vastus_medialis", .020, .017),
                ("vasint", "vastus_intermedius", .016, .014),
                ("bflh", "biceps_femoris_long", .020, .018),
                ("bfsh", "biceps_femoris_short", .015, .014),
                ("semiten", "semitendinosus", .018, .015),
                ("semimem", "semimembranosus", .023, .021),
                ("gasmed", "gastrocnemius", .020, .022),
                ("gaslat", "gastrocnemius", .019, .020),
                ("soleus", "soleus", .024, .018),
            ):
                owner, a, b = (shin, kn, ak) if key in ("gasmed", "gaslat", "soleus") else (thigh, hp, kn)
                bind(label, owner, _fitted_belly(fitted[key], a, b, width*scale, depth*scale))
            add("adductors", thigh, hp-.026*lateral, kn-.005*lateral, .035, .028)
            add("tibialis_anterior", shin, kn+.014*lateral+.008*front, ak+.01*front, .02, .018)
            continue
        add("quadriceps", thigh, hp-.009*front, kn+.016*front, .032, .029)
        add("vastus_lateralis", thigh, hp+.012*lateral-.010*front, kn+.007*lateral+.006*front, .028, .027)
        add("adductors", thigh, hp-.026*lateral, kn-.005*lateral, .035, .028)
        add("hamstrings", thigh, hp-.022*front, kn-.011*front, .042, .036)
        for offset in (-.009, .009):
            add("gastrocnemius", shin, kn-.014*front+offset*lateral,
                kn*.30+ak*.70-.014*front, .023, .030)
        add("soleus", shin, kn*.77+ak*.23-.01*front, ak-.009*front, .028, .022)
        add("tibialis_anterior", shin, kn+.014*lateral+.008*front, ak+.01*front, .02, .018)

    combined = trimesh.util.concatenate(parts)
    combined.metadata["anatomy_bindings"] = bindings
    return combined

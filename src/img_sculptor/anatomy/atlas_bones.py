"""Opt-in CT-derived shape guides registered to the existing 20-joint character."""
from functools import lru_cache
from importlib.resources import files

import numpy as np
import trimesh

NOTICE = "Atlas-NOTICE.md"
SOURCE = "https://doi.org/10.57967/hf/10464"


def credits():
    return files("img_sculptor").joinpath("resources", NOTICE).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _atlas():
    with files("img_sculptor").joinpath("resources", "atlas_bones.npz").open("rb") as src:
        with np.load(src, allow_pickle=False) as pack:
            data = dict(pack)
    for values in data.values():
        values.setflags(write=False)
    return data


def _mesh(name, points, sign=1):
    faces = _atlas()[name+"_tri"].copy()
    if sign == -1:
        points = points * [-1, 1, 1]
        faces = faces[:, ::-1]
    return trimesh.Trimesh(points, faces, process=False)


def _shape(name):
    return _atlas()[name].astype(float)


def _fit_box(name, center, size, sign=1):
    v = _shape(name)
    return _mesh(name, center + ((v-v.min(0))/np.ptp(v, axis=0)-.5)*size, sign)


def _shaft(name, proximal, distal, start, end, width, sign):
    """Transfer a bone between reference joint centers in mm and posed joints in m."""
    v = _shape(name+"_LEFT")-proximal
    axis = np.subtract(distal, proximal)
    t = (v@axis)/(axis@axis)
    lateral = v-t[:, None]*axis
    # Work in the left-side frame before reflecting each right-side triangle.
    start = start*[sign, 1, 1]
    span = end*[sign, 1, 1]-start
    basis = trimesh.geometry.align_vectors(axis/np.linalg.norm(axis), span/np.linalg.norm(span))
    points = start+t[:, None]*span+width*(lateral@basis[:3, :3].T)
    return _mesh(name+"_LEFT", points, sign)


def _small_bone(center, radii, skew):
    """Make a closed, individually shaped guide from a tapered ellipsoid."""
    mesh = trimesh.creation.icosphere(subdivisions=2)
    points = mesh.vertices.copy()
    # A small taper gives the ends different widths while preserving a closed
    # mesh. These procedural shapes are not part of the CT atlas.
    points[:, 0] *= 1 + skew*points[:, 1]
    mesh.vertices = center + points*np.asarray(radii)
    return mesh


def _hand_bones(wrist, elbow, height, side):
    """Place eight small procedural guides using the fitted hand coordinate frame."""
    from img_sculptor.anatomy.hands import hand_coordinates

    # Template-space X is across the palm, Y is toward the fingers and Z is
    # its thickness. Named shapes are schematic and do not model cartilage.
    specs = (
        ("scaphoid", -.070, .085, -.008, .024, .028, .021, .25),
        ("lunate", -.024, .087, -.006, .022, .025, .020, -.20),
        ("triquetrum", .021, .088, -.008, .021, .025, .020, .15),
        ("pisiform", .063, .091, -.020, .013, .017, .015, .10),
        ("trapezium", -.073, .143, -.006, .022, .025, .020, -.18),
        ("trapezoid", -.026, .145, -.005, .019, .023, .018, .15),
        ("capitate", .018, .146, -.005, .024, .027, .020, .22),
        ("hamate", .067, .145, -.006, .023, .026, .020, -.20),
    )
    for label,x,y,z,rx,ry,rz,skew in specs:
        mesh = _small_bone(np.array([x,y,z]), (rx,ry,rz), skew)
        mesh.vertices = hand_coordinates(mesh.vertices, wrist, elbow, height, side)[0]
        if mesh.volume < 0:
            mesh.invert()
        yield label, mesh


def _foot_bones(ankle, height, side):
    """Seven procedural tarsal guides inside the existing fitted boot."""
    sign = 1 if side == "L" else -1
    # Offsets and radii are fractions of stature in the +Z foot direction.
    specs = (
        ("talus", 0., -.014, .001, .010, .008, .012, .18),
        ("calcaneus", 0., -.022, -.019, .010, .008, .016, -.15),
        ("navicular", -.001, -.022, .022, .010, .006, .008, .20),
        ("cuboid", .011, -.023, .036, .008, .006, .010, -.18),
        ("medial_cuneiform", -.010, -.023, .037, .006, .006, .007, .14),
        ("intermediate_cuneiform", -.003, -.023, .039, .004, .005, .006, -.12),
        ("lateral_cuneiform", .004, -.023, .040, .004, .005, .006, .17),
    )
    for label,x,y,z,rx,ry,rz,skew in specs:
        center = ankle + height*np.array([sign*x,y,z])
        yield label, _small_bone(center, height*np.array([rx,ry,rz]), skew)


def fit_bones(lm, parts, bindings):
    """Replace the corresponding procedural guides while retaining their rig owners."""
    h = lm.total_height
    j = {k: np.array(v) for k, v in lm.joints.items()}
    result, ranges = [], []

    def add(joint, label, obj):
        end = (ranges[-1][0] if ranges else 0)+len(obj.vertices)
        ranges.append([end, joint, label])
        result.append(obj)

    # Share the reference skull frame across the cranium and mandible.
    for name, label in (("SKULL_CRANIAL_MAXILLA", "cranium"), ("SKULL_MANDIBLE", "mandible")):
        xyz = _shape(name)-[238, 1515, -221]
        xyz *= [lm.head_width*.83/141, lm.head_height*.89/209, lm.head_depth*.79/190]
        xyz += [0, lm.y_chin+.045*lm.head_height, .017*lm.head_depth]
        if label == "mandible":
            # Taper the mandibular body to the narrower template chin.
            lower = np.clip(1-(xyz[:, 1]-lm.y_chin)/(.21*lm.head_height), 0, 1)
            xyz[:, 0] *= 1-.30*lower
            xyz[:, 1] += .028*lm.head_height*lower
        add("head", label, _mesh(name, xyz))

    # The three reference vertebrae are repeated and scaled by region. Each
    # vertebral body follows the existing curved spine, with its arch posterior.
    templates = {"spine_lumbar": "L3", "spine_thoracic": "T6", "neck": "C4"}
    replace = {"spinous_process", "sacrum", "ilium", "sacroiliac_bridge", "ischium",
               "superior_ramus", "inferior_ramus", "acromion", "scapula", "humerus",
               "humeral_head", "radius", "ulna", "femur", "femoral_neck", "patella",
               "tibia", "fibula", "carpals", "hindfoot"}
    for obj, (_, joint, label) in zip(parts, bindings):
        if joint == "head" or label in replace:
            continue
        if label == "vertebra":
            template = "VERTEBRA_"+templates[joint]
            width, height, depth = obj.extents
            center = obj.bounds.mean(axis=0)-[0, 0, .27*depth]
            obj = _fit_box(template, center, [1.64*width, 1.14*height, 1.12*depth])
        add(joint, label, obj)

    pelvis = j["pelvis"]
    scale = [lm.half_hip*.85/150, h*.00053, lm.depth_pelvis*.0033]
    sacrum = (_shape("SACRUM")-[239, 880, -228])*scale
    add("pelvis", "sacrum", _mesh("SACRUM", sacrum+[pelvis[0], lm.y_hip, 0]))
    for side, sign in (("L", 1), ("R", -1)):
        shoulder, elbow, wrist, hip, knee, ankle = [
            j[k+"_"+side] for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
        hemipelvis = (_shape("HIP_LEFT")-[239, 880, -228])*scale
        add("pelvis", "ilium", _mesh("HIP_LEFT", hemipelvis+[sign*pelvis[0], lm.y_hip, 0], sign))
        scapula = _fit_box("SCAPULA_LEFT", [lm.half_shoulder*.49, shoulder[1]-.042*h, -.031*h],
                           [lm.half_shoulder*.43, .072*h, .030*h], sign)
        add("clavicle_"+side, "scapula", scapula)
        # Paired forearm and shin bones share a registration axis.
        socket = shoulder+np.array([-sign*.006, -.019, 0])*h
        for label, owner, a, b, start, end, width in (
            ("humerus", "shoulder", [405,1460,-246], [462,1216,-302], socket, elbow, .000405),
            ("radius", "elbow", [462,1216,-302], [428,1052,-172], elbow, wrist*.93+elbow*.07, .000310),
            ("ulna", "elbow", [462,1216,-302], [428,1052,-172], elbow, wrist*.93+elbow*.07, .000310),
            ("femur", "hip", [334,885,-226], [310,507,-240], hip, knee, .000405),
            ("tibia", "knee", [310,507,-240], [281,174,-259], knee, ankle, .000443),
            ("fibula", "knee", [310,507,-240], [281,174,-259], knee, ankle, .000443),
            ("patella", "knee", [310,507,-240], [281,174,-259], knee, ankle, .000443),
        ):
            add(owner+"_"+side, label, _shaft(label.upper(), a, b, start, end, h*width, sign))
        for label, obj in _hand_bones(wrist, elbow, h, side):
            add("wrist_"+side, label, obj)
        for label, obj in _foot_bones(ankle, h, side):
            add("ankle_"+side, label, obj)
    mesh = trimesh.util.concatenate(result)
    mesh.metadata["anatomy_bindings"] = ranges
    return mesh

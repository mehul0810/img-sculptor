"""A single indexed garment from the waistband through both inseams to the cuffs."""

import numpy as np
from scipy.interpolate import PchipInterpolator
import trimesh
from img_sculptor.anatomy.drape import relax_tube


def build_trousers(lm, genome, segments):
    """Join both legs to one waistband, sharing the vertices at the crotch."""
    n = max(16, min(56, int(segments)))
    outer = 3*n//4
    h = lm.total_height
    shift = lm.joints["pelvis"][0]
    hip = lm.y_hip
    junction_y = hip-.049*h
    start_y = lm.y_ankle+.002*h
    fabric = .92+.1*genome.muscle_mass+.17*genome.body_fat
    vertices, faces, bindings = [], [], []

    def ring(points):
        start = len(vertices)
        vertices.extend(points)
        return np.arange(start, start+len(points))

    def connect(lower, upper):
        a, b = lower, np.roll(lower, -1)
        c, d = upper, np.roll(upper, -1)
        faces.extend(np.column_stack((a, b, d)))
        faces.extend(np.column_stack((a, d, c)))

    def cap(loop):
        center = ring([np.mean([vertices[i] for i in loop], axis=0)])[0]
        faces.extend(np.column_stack((loop, np.roll(loop, -1), np.full(len(loop), center))))

    # Horizontal sections of the pelvis. The lowest ring is split between
    # the legs. Only the inner edges run through the crotch from back to front.
    angle = np.arange(2*outer)*np.pi/outer
    x, z = np.sin(angle), np.cos(angle)
    pelvis = []
    for dy, rx, rz, indentation in [
        (-.049, .98, .411, .37), (-.039, .987, .443, .23),
        (-.022, 1., .492, .095), (-.004, .994, .507, .048),
        (.015, .983, .494, .015), (.035, .91, .428, 0),
    ]:
        width = shift + rx*lm.half_hip*x
        depth = lm.depth_pelvis*rz*z*(1-indentation*np.exp(-(x/.27)**2))-.005*h
        y = np.full_like(x, hip+dy*h)
        pelvis.append(ring(np.column_stack((width, y, depth))))
    for low, high in zip(pelvis, pelvis[1:]):
        connect(low, high)
    cap(pelvis[-1])
    seam = np.linspace(vertices[pelvis[0][outer]], vertices[pelvis[0][0]], n-outer+1)[1:-1]
    seam[:, 1] += .006*h*np.sin(np.linspace(0, np.pi, len(seam)+2)[1:-1])
    inside = ring(seam)
    bindings.append([len(vertices), "pelvis"])

    theta = (np.arange(n)-outer/2)*(2*np.pi/n)+np.pi/2
    sine, cosine = np.sin(theta), np.cos(theta)
    knee_at = (lm.y_knee-start_y)/(junction_y-start_y)
    heights = np.linspace(0, 1, max(42, n*2), endpoint=False)
    profile = PchipInterpolator(
        [0, .015, .065, .17, knee_at-.10, knee_at, knee_at+.10, .82, 1],
        [[.032, .033], [.033, .034], [.034, .037], [.036, .040], [.038, .043],
         [.037, .040], [.039, .042], [.046, .049], [.050, .056]],
    )
    for sign, side in ((1, "L"), (-1, "R")):
        path = [lm.joints[f"{joint}_{side}"] for joint in ("ankle", "knee", "hip")]
        centerline = PchipInterpolator([point[1] for point in path], path)
        boundary = (np.r_[pelvis[0][:outer+1], inside] if sign > 0
                    else np.r_[pelvis[0][0], pelvis[0][:outer-1:-1], inside])
        target = np.asarray([vertices[k] for k in boundary])
        previous = None
        leg_rings = []
        for t, (radius, depth) in zip(heights, profile(heights)):
            y = start_y+t*(junction_y-start_y)
            cx, _, cz = centerline(y)
            # Short diagonal compression folds collect above shoes and knees.
            knee = np.exp(-((t-knee_at)/.084)**2)
            hem = np.exp(-((t-.067)/.06)**2)
            thigh = np.exp(-((t-.96)/.1)**2)
            phase = t + .026*sine + .012*np.sin(theta*2+sign) + .006*sign
            phase += .011*np.sin(22*t+sign)*np.sin(theta+.7*sign)
            fold = (.0021*knee + .0019*hem + .0014*thigh)*(
                np.sin(98*phase) + .52*np.sin(154*phase+2*theta))
            fold *= .70 + .30*np.cos(2*theta+sign*12*t)
            fold += .00085*np.cos(6*theta+4*t)
            # Limit the inner radius when the stance narrows.
            rx = min(radius*fabric*h, abs(cx)-.003*h)
            xyz = np.column_stack((cx+sign*sine*(rx+h*fold), np.full(n, y),
                                   cz+cosine*h*(depth*fabric+fold)))
            blend = np.clip((t-.84)/.16, 0, 1)
            blend = blend*blend*(3-2*blend)
            xyz[:, (0, 2)] += blend*(target[:, (0, 2)]-xyz[:, (0, 2)])
            current = ring(xyz)
            leg_rings.append(current.copy())
            if sign < 0:
                current = current[::-1]
            if previous is None:
                cap(current[::-1])
            else:
                connect(previous, current)
            previous = current
        connect(previous, boundary if sign > 0 else boundary[::-1])
        # Retain the shared waistband and the cuff while allowing a small
        # gravity-driven rest-pose adjustment along each trouser leg.
        grid = np.asarray([[vertices[i] for i in row] for row in leg_rings])
        pinned = np.zeros(len(grid), dtype=bool)
        pinned[:2] = True
        pinned[-3:] = True
        grid = relax_tube(grid, pinned, inset=.006*h/1.7,
                          max_displacement=.004*h/1.7, gravity=.00008*h/1.7)
        for row, xyz in zip(leg_rings, grid):
            for index, vertex in zip(row, xyz):
                vertices[index] = vertex
        bindings.append([len(vertices), "leg_"+side])

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.metadata["surface_bindings"] = bindings
    # Front and rear panels share a continuous projected twill chart.
    uv = np.column_stack((.5+(mesh.vertices[:, 0]-shift)/(.4*h),
                          (mesh.vertices[:, 1]-start_y)/(hip+.035*h-start_y)))
    return "trousers", mesh, uv

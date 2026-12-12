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
    vertices, faces, bindings, panels = [], [], [], []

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
            # Localized diagonal compression around the articulated knees and
            # above the boots. Each shallow furrow has a softer raised edge.
            # Alternating offsets and visible-side envelopes prevent a stack
            # of identical full-circumference rings on both legs.
            fold = np.zeros(n)
            for offset, slope, width, amp, side_phase in (
                (-.114, -.047, .019, .0016, -.8),
                (-.045, .032, .014, .0026, .2),
                (-.006, -.026, .016, .0031, 1.1),
                (.039, .037, .019, .0020, -.7),
                (.128, -.031, .015, .0012, .6),
            ):
                station = (knee_at + offset + sign*.008 + slope*(1+sign*.22)*sine
                           + .006*np.sin(theta+side_phase))
                d = (t-station)/width
                crease = np.exp(-d*d) - .52*np.exp(-((d-1.5)/1.1)**2)
                region = .48 + .52*np.clip((cosine + np.cos(theta+side_phase*sign))*.5, 0, 1)
                fold -= (1+sign*.10)*amp*crease*region
            for offset, slope, width, amp in ((.041,.018,.014,.0021),(.079,-.024,.020,.0020),
                                              (.16, .055, .020, .0017)):
                d = (t-offset-slope*(1+sign*.2)*sine-sign*.006)/width
                crease = np.exp(-d*d)-.45*np.exp(-((d-1.4)/1.15)**2)
                fold -= amp*crease*(.58+.42*np.clip(cosine, 0, 1))
            # A broad angled fold settles onto the front of the boot. The
            # effect fades at the pinned hem so the opening remains stable.
            break_line = .085 + sign*.008 + .033*sine + .012*np.sin(2*theta+.6*sign)
            d = (t-break_line)/.037
            front = np.maximum(cosine, 0.)**1.4
            hem_fade = np.clip(t/.035, 0., 1.)
            fold += hem_fade*front*.0019*(np.exp(-((d-1.0)/1.45)**2)-.8*np.exp(-d*d))
            # A broad tension line on the upper thigh fades into the seam.
            d = (t-.88-sign*.006-.035*sine)/.036
            fold -= .0008*np.exp(-d*d)*np.clip(cosine, 0, 1)
            fold += .00045*np.cos(4*theta+4*t+sign*.7)
            # Recess the outseam and the two edges of the articulated knee panel.
            front = np.maximum(cosine, 0)
            fold -= .00125*np.exp(-((theta-np.pi/2)/.12)**2)
            for border in (-.125, .105):
                fold -= .0011*front*np.exp(-((t-knee_at-border-.02*front)/.009)**2)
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
        # The cap center interrupts the first two rows in the vertex buffer.
        panels.append(["leg_"+side, int(leg_rings[1][0]), len(grid)-1, n])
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
    mesh.metadata["panels"] = panels
    # Front and rear panels share a continuous projected twill chart.
    uv = np.column_stack((.5+(mesh.vertices[:, 0]-shift)/(.4*h),
                          (mesh.vertices[:, 1]-start_y)/(hip+.035*h-start_y)))
    return "trousers", mesh, uv

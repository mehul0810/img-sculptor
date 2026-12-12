"""Fitted jacket and collar. Coordinates are metres, +Y up and +Z forward."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
import trimesh

from img_sculptor.anatomy.skin_envelope import _limb_tube, _loft_tube
from img_sculptor.anatomy.drape import relax_tube
from img_sculptor.anatomy.garment_edges import jacket_edges


def build_torso(lm, genome, clothing, segments):
    """Build a shaped shell and place the hardware on its actual curved surface."""
    parts = []
    h = lm.total_height
    scale = h / 1.70
    n = max(28, segments * 2)
    a = np.linspace(-np.pi, np.pi, n, endpoint=False)
    x, z = np.sin(a), np.cos(a)

    def loft(region, rings):
        mesh, uv = _loft_tube(rings)
        parts.append((region, mesh, uv))

    def trim(region, path, radius, depth=None, sides=8):
        mesh, uv = _limb_tube(list(path), [(radius*scale, (depth or radius)*scale)]*len(path), sides)
        parts.append((region, mesh, uv))

    hip = lm.y_hip
    bottom = hip + .014*h
    if clothing.jacket_hem_from_top is not None:
        # Preserve waistband overlap and leave room for the hip-to-waist curve.
        bottom = np.clip((1-clothing.jacket_hem_from_top)*h, hip-.012*h, hip+.025*h)
    top = lm.y_chin - .0015*h
    neck_w = lm.head_width * (.302 + .04*genome.biological_dimorphism)
    neck_d = lm.head_depth * .293
    shift = lm.joints["pelvis"][0]

    # Controls are sorted by construction even at the limits of limb_length_factor.
    waist = max(lm.y_navel, bottom + .029*h)
    shoulder = lm.y_shoulder
    collar = lm.y_neck_base
    widths = [lm.half_hip*1.035, lm.half_hip*1.045, lm.half_waist*1.056,
              lm.half_chest*.94, lm.half_chest*1.005,
              lm.half_shoulder*1.016, lm.half_shoulder*.927,
              lm.half_shoulder*.676, neck_w*1.35, neck_w*1.32, neck_w*1.34]
    depths = [lm.depth_pelvis*.534, lm.depth_pelvis*.546, lm.depth_waist*.545,
              lm.depth_chest*.514, lm.depth_chest*.563,
              lm.depth_chest*.481, lm.depth_chest*.407,
              lm.depth_chest*.315, neck_d*1.315, neck_d*1.27, neck_d*1.29]
    levels = [bottom, bottom+.009*h, waist, (waist+lm.y_chest)*.5, lm.y_chest,
              shoulder-.025*h, shoulder, shoulder+.012*h, collar, top-.004*h, top]
    profile = PchipInterpolator(levels, np.column_stack((widths, depths)))
    section_y = np.unique(np.r_[levels, np.linspace(bottom, top, 2*segments+10)])
    radii = profile(section_y)
    sin, cos = x[None, :], z[None, :]
    v = ((section_y-bottom)/(top-bottom))[:, None]
    side = np.abs(sin)
    # Short ridges form between the stiff placket, pockets and side seams.
    # Vary the compression and tension lines across the two front panels.
    phase = v + .17*side + .022*np.sin(4*a) + .025*sin
    folds = (.0014*np.sin(54*phase) + .0009*np.sin(97*phase+.6))*np.exp(-((v-.25)/.21)**2)
    for level, slope, spread, rise in ((.08, .065, .23, .0032), (.245, -.12, .27, .004),
                                        (.37, .086, .23, .0035), (.52, -.16, .19, .004)):
        line = level + slope*(side-.5) + .025*np.sin(5*a+level*37)
        cross = (v-line)/.019
        tension = np.exp(-((side-.64-.09*cos)/spread)**2)
        folds += rise*tension*(np.exp(-cross**2)-.72*np.exp(-((cross-1.35)/1.2)**2))
    folds += .0028*np.sin(47*(v-.25*side)) * np.exp(-((v-.59)/.105)**2)*side**2
    folds += .0015*np.sin(124*v+2*sin) * np.exp(-((v-.94)/.046)**2)
    # Local wrinkles under each arm and around the hem. Keep the zipper straight.
    folds += .0036*np.sin(104*v-15*side+sin) * np.exp(-((v-.64)/.092)**2)*side**2
    folds += .0028*np.sin(5*a+18*v) * np.exp(-((v-.118)/.095)**2)
    folds += .0036*np.sin(5*a+52*v+2*sin) * np.exp(-((v-.53)/.17)**2)*side
    folds += .0024*np.cos(76*v+17*side+.65*sin) * np.exp(-((v-.66)/.10)**2)
    folds += .0023*np.sin(13*a+16*v) * np.exp(-((v-.93)/.085)**2)
    # Soft diagonal tension lines lead from each underarm toward the side
    # waist. They are local to the front side panels and diminish at the
    # zipper and shoulder seam.
    for sign in (-1, 1):
        angle_delta = np.arctan2(np.sin(a-sign*1.04), np.cos(a-sign*1.04))
        area = np.exp(-(angle_delta/.47)**2)[None, :]
        for level, slope, amp in ((.46, .095, .0018), (.58, -.11, .0022)):
            d = (v-level-slope*angle_delta[None, :])/.035
            folds += amp*area*(np.exp(-((d-1.1)/1.45)**2)-.78*np.exp(-d*d))
    folds *= scale * (.17 + .83*side**.7)
    contour_x = (radii[:, 0, None]+folds)*sin
    contour_y = section_y[:, None] + np.zeros_like(contour_x)
    contour_z = (radii[:, 1, None]+folds)*cos
    # Shape the yoke into a gentle shoulder slope. The narrow upper
    # collar and the lower torso are unaffected, and the continuous
    # falloff preserves the original ring and seam indexing.
    shoulder_band = np.exp(-((section_y[:, None]-shoulder)/(.036*h))**2)
    contour_y -= .006*h*side**1.7*shoulder_band
    # The closed collar is slightly lower at the front and retains height
    # at the nape. Taper the offset smoothly into its base.
    neck_rise = np.clip((section_y[:, None]-collar)/max(top-collar, 1e-9), 0., 1.)
    contour_y -= .004*h*neck_rise**2*np.maximum(cos, 0.)**2
    contour_z += scale * (.006*np.exp(-((v-.53)/.22)**2)-.006)
    contour_z += .020*scale*(1-genome.biological_dimorphism)*np.exp(
        -((v-.59)/.125)**2-((side-.41)/.31)**2)*np.maximum(cos, 0)
    # Offset the stitched yoke and hem in the shell itself. A thin crossing
    # mesh produces broken lines where the shell and trim share a depth.
    for level in (bottom+.005*h, shoulder-.033*h, collar+.001*h):
        groove = -.0014*scale*np.exp(-((contour_y-level)/(.0034*scale))**2)
        contour_z += groove*cos
        contour_x += groove*sin
    contour_x += shift*np.clip(1-v*2.5, 0, 1)
    rings = np.stack((contour_x, contour_y, contour_z), axis=-1)
    # Keep the collar fixed after shaping. The inset tube is a conservative proxy, because
    # an observed body surface is not available beneath the clothing.
    rings = relax_tube(rings, section_y >= collar, inset=.008*scale,
                       max_displacement=.006*scale, gravity=.00004*scale)
    loft("shell", rings)
    parts[-1][1].metadata["panels"] = [["shell", 0, len(rings), n]]
    # Use physical distance along the jacket instead of the index of a control ring.
    parts[-1][2][:-2, 1] = np.repeat(v[:, 0], n)
    shell, uv = jacket_edges(parts[-1][1], parts[-1][2], rings, section_y, shoulder, h)
    parts[-1] = ("shell", shell, uv)

    def surface(y, angle, offset=.001):
        y, angle = np.broadcast_arrays(y, angle)
        row = np.clip(np.searchsorted(section_y, y)-1, 0, len(section_y)-2)
        f = ((y-section_y[row])/(section_y[row+1]-section_y[row]))[..., None]
        col = (angle/(2*np.pi)+.5)*n
        i, j = col.astype(int) % n, (col.astype(int)+1) % n
        g = (col-np.floor(col))[..., None]
        p0 = rings[row, i]*(1-g)+rings[row, j]*g
        p1 = rings[row+1, i]*(1-g)+rings[row+1, j]*g
        return p0*(1-f)+p1*f+offset*scale*np.stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)), axis=-1)

    # Rolled collar and yoke piping on the garment surface.
    arcs = np.linspace(-np.pi, np.pi, n+1)
    trim("cuff", surface(top-.0025*scale, arcs), .00130)
    trim("stitch", surface(shoulder-.035*h+.006*scale*np.cos(2*arcs), arcs, .0009), .00095)
    trim("cuff", surface(bottom+.010*scale, arcs), .00115)
    # Front placket, two narrow zip welts and the pull.
    trim("zip", surface(section_y, 0), .0062, .0019, 12)
    trim("metal", surface(section_y, 0, .003), .00135, .00095)
    # Small ribs across the central zipper chain.
    for level in np.arange(top-.045*scale, bottom, -.007*scale):
        trim("zip", surface(level, np.array([-.016, .016]), .004), .00073, sides=6)
    for sign in (-1, 1):
        trim("stitch", surface(section_y, sign*.008*scale/radii[:, 0], .001), .0006)
        y = np.linspace(bottom+.032*h, bottom+.126*h, 22)
        ang = sign*np.linspace(.94, .66, len(y))
        trim("zip", surface(y, ang), .0047, .0018)
        trim("stitch", surface(y, ang+sign*.052), .00082)
        trim("metal", surface(y[-3:], ang[-3:], .003), .0021, .0015)
        # Subtle shoulder seam crossing the chest onto the back.
        y = np.linspace(shoulder-.035*h, shoulder+.006*h, 16)
        trim("stitch", surface(y, sign*np.linspace(1.02, 1.32, len(y))), .00088)
    if clothing.chest_pocket_side:
        # A vertical welt tracks the curved chest with a short pull at the top.
        y = np.linspace(lm.y_chest-.022*h, shoulder-.042*h, 26)
        x = clothing.chest_pocket_side*.028*h
        angle = np.arcsin(x/profile(y)[:, 0])
        trim("zip", surface(y, angle, .0016), .0061, .0022, 12)
        for offset in (-.0076, .0076):
            edge = np.arcsin((x+offset*scale)/profile(y)[:, 0])
            trim("stitch", surface(y, edge, .0012), .0007)
        trim("metal", surface(y[-5:], angle[-5:], .0044), .0025, .0016)
    trim("metal", surface(np.linspace(top-.037*scale, top-.006*scale, 6), .037, .005), .004, .0025)
    if clothing.has_backpack:
        # Soft rectangular pack, separate from the coat rather than a torso bulge.
        pack = trimesh.creation.icosphere(subdivisions=3)
        xyz = np.asarray(pack.vertices)
        uv = np.column_stack((.5+np.arctan2(xyz[:, 0], xyz[:, 2])/(2*np.pi), .5+.5*xyz[:, 1]))
        pack.vertices = np.sign(xyz)*np.abs(xyz)**.48 * np.array([.145, .202, .073])*scale
        pack.apply_translation([0, (lm.y_chest+waist)*.5+.05*scale, -.154*scale])
        parts.append(("pocket", pack, uv))
        for sign in (-1, 1):
            angles = sign*np.linspace(.74, 1.15, 23)
            path = surface(np.linspace(waist, shoulder+.012*h, len(angles)), angles, .004)
            anchor = np.array([sign*.093, 0, -.154])*scale
            trim("pocket", np.vstack((anchor+[0, waist, 0], path,
                                       anchor+[0, shoulder, 0])), .017, .006, 12)
    return parts

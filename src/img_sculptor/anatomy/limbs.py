"""Procedural limb components for the local character generator.

The meshes are independent closed surfaces, with a local UV per vertex.  Their
shape and material assignments are priors rather than measurements from a photo.
"""
from __future__ import annotations

import math
import numpy as np
import trimesh

from scipy.interpolate import PchipInterpolator

from img_sculptor.anatomy.skin_envelope import _limb_tube, _loft_tube
from img_sculptor.anatomy.trousers import build_trousers
from img_sculptor.anatomy.drape import relax_tube
from img_sculptor.anatomy.hands import build_hand


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _tube(points, radii, count, folds=0.0, fold_phase=0.0):
    points = np.asarray(points, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if folds:
        t = np.arange(len(points), dtype=float)
        refined = np.linspace(0, len(points)-1, (len(points)-1)*(7 if count >= 32 else 4)+1)
        points = PchipInterpolator(t, points)(refined)
        radii = PchipInterpolator(t, radii)(refined)
    mesh, uv = _limb_tube(list(points), [tuple(r) for r in radii], sections=count)
    if folds:
        verts = np.array(mesh.vertices, copy=True)
        for i, point in enumerate(points):
            angle = np.arange(count) * (2 * np.pi / count)
            # Short oblique furrows cluster at the bent elbow and above the
            # cuff. Restrict each to part of the sleeve circumference.
            u = i / max(1, len(points)-1)
            wave = np.zeros(count)
            for station, slope, width, strength, phase in (
                (.476, -.051, .021, .38, -.45),
                (.585, .035, .021, .69, .1),
                (.637, -.035, .021, .85, 1.5),
                (.691, .041, .024, .72, -.8),
                (.810, .051, .021, .46, -1.2),
                (.878, -.033, .021, .54, .9),
                (.929, .024, .022, .37, -.5),
            ):
                distance = (u-station-slope*np.sin(angle+phase+fold_phase)) / width
                crease = np.exp(-distance**2)-.48*np.exp(-((distance-1.45)/1.10)**2)
                arc = .23+.77*np.clip(.5+.5*np.sin(angle+phase+fold_phase), 0, 1)
                wave -= 1.35*strength*crease*arc
            # Elbow compression falls mostly on the inner sleeve. Its softer
            # opposing ridge fades toward the side instead of circling the arm.
            elbow = .666 + .025*np.sin(angle+.4+fold_phase)
            radial = (u-elbow)/.036
            inner = (.5+.5*np.cos(angle-.45+fold_phase))**2
            wave += .50*inner*(np.exp(-((radial-1.25)/1.4)**2)
                               -.8*np.exp(-radial**2))
            # Fine folds flow into the fixed cuff rather than ending as an
            # abrupt ring. Fade completely over the pinned endpoint rows.
            wrist = .87+.018*np.sin(angle+fold_phase)
            radial = (u-wrist)/.034
            cuff_fade = np.clip((.97-u)/.12, 0., 1.)
            wave += cuff_fade*.25*(.35+.65*np.maximum(np.cos(angle+.25),0.))*(
                np.exp(-((radial-1.2)/1.3)**2)-.75*np.exp(-radial**2))
            wave += .07*np.sin(2*angle+fold_phase)*np.exp(-((u-.42)/.21)**2)
            section = slice(i*count, (i+1)*count)
            verts[section] = point + (verts[section]-point)*(1 + folds*wave[:, None])
        ring_vertices = verts[:len(points)*count].reshape(len(points), count, 3)
        pinned = np.zeros(len(points), dtype=bool)
        pinned[:2] = True
        pinned[-2:] = True
        # The ends stay aligned with the shoulder and separate cuff. The
        # inset tube is a proxy rather than a measured arm surface.
        scale = np.linalg.norm(points[-1]-points[0]) / .55
        verts[:len(points)*count] = relax_tube(
            ring_vertices, pinned, inset=.007*scale, max_displacement=.004*scale,
            gravity=.00008*scale).reshape(-1, 3)
        mesh.vertices = verts
    if mesh.volume < 0:
        mesh.invert()
    return mesh, uv


def _ellipsoid(center, scale, subdivisions=2):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    p = np.asarray(m.vertices).copy()
    u = (np.arctan2(p[:, 0], p[:, 2]) / (2 * np.pi) + 0.5) % 1
    v = np.arcsin(np.clip(p[:, 1], -1, 1)) / np.pi + 0.5
    m.vertices = p * np.asarray(scale) + np.asarray(center)
    return m, np.column_stack((u, v))


def build_limbs(lm, genome, clothing, segments=44):
    """Return material-region mesh components with normalized per-vertex UVs."""
    n = max(16, min(48, int(segments)))
    parts = [build_trousers(lm, genome, n)]
    j = {k: np.asarray(v, dtype=float) for k, v in lm.joints.items()}
    h = lm.total_height
    build = 0.88 + 0.24 * genome.muscle_mass + 0.24 * genome.body_fat

    def add_tube(region, pts, radii, sides=n, folds=0.0, fold_phase=0.0):
        m, uv = _tube(pts, radii, sides, folds, fold_phase)
        parts.append((region, m, uv))

    def add_ellipsoid(region, center, scale, subdivisions=2):
        m, uv = _ellipsoid(center, scale, subdivisions)
        parts.append((region, m, uv))

    for sign, side in ((1, 'L'), (-1, 'R')):
        first_arm = len(parts)
        sh, el, wr = (j[f'{key}_{side}'] for key in ('shoulder', 'elbow', 'wrist'))
        ak = j[f'ankle_{side}']
        coat = clothing.has_jacket
        boots = clothing.has_boots
        arm_region = 'jacket' if coat else 'skin'
        pad = 0.010 if coat else 0.0
        # Multiple rings around the elbow provide a gentler change in volume.
        arm_t = [.19, .30, .49, .65, .82, 1]
        arm_points = [
            sh + np.array([-sign*.035*h, -.010*h, 0]),
            sh + np.array([-sign*.017*h, -.017*h, 0]),
            sh + np.array([-sign*.004*h, -.024*h, 0]),
        ] + [sh * (1-t) + el*t for t in arm_t]
        arm_points += [el*.74+wr*.26, el*.43+wr*.57, el*.16+wr*.84, wr]
        a = [(.013,.016),(.029,.035),(.041,.044),(.046,.047),(.046,.045),(.044,.042),(.042,.040),(.039,.037),(.038,.036),(.039,.036),(.037,.034),(.033,.030),(.029,.026)]
        add_tube(arm_region, arm_points, [((x*build+pad)*h/1.7,(z*build+pad)*h/1.7) for x,z in a], folds=.11 if coat else 0, fold_phase=sign*.7)
        if coat:
            sleeve = parts[-1][1]
            sleeve.metadata["panels"] = [["sleeve_"+side, 0, (len(sleeve.vertices)-2)//n, n]]
        direction = _unit(wr-el)
        if coat:
            add_tube('cuff', [wr-direction*.041*h/1.7, wr-direction*.025*h/1.7, wr+direction*.002*h/1.7], [(.045*h/1.7,.042*h/1.7),(.044*h/1.7,.041*h/1.7),(.040*h/1.7,.037*h/1.7)], n)
        hand, hand_uv = build_hand(wr, el, h, side)
        parts.append(('skin', hand, hand_uv))

        first_leg = len(parts)
        # Foot extends forward along +Z. The sole is kept above floor level.
        if boots:
            scale = h/1.7
            # Loft closed sections along the foot; the flattened lower edge and
            # broad toe form a grounded sole and an enclosed boot upper.
            zs = [-.068,-.058,-.025,.015,.055,.105,.145,.166,.178]
            widths = [.019,.038,.045,.048,.050,.052,.047,.037,.012]
            tops = [.059,.079,.093,.103,.091,.070,.055,.047,.034]
            def shoe_mesh(bottom, extra, region):
                rings=[]
                sides=max(16,n)
                theta=np.linspace(0,2*np.pi,sides,endpoint=False)
                for z,w,top in zip(zs,widths,tops):
                    if region == 'sole':
                        w += .0025
                    # Upper half is rounded, lower half is flat and thick.
                    yy = np.sin(theta)
                    if region == 'sole':
                        y = bottom + extra*np.sign(yy)*abs(yy)**.40
                    else:
                        y = np.where(yy >= 0, bottom + (top-bottom)*yy, bottom + extra*yy)
                    y += .009 * np.clip((z-.129)/.049, 0, 1)**2
                    rings.append(np.column_stack((ak[0]+w*scale*np.cos(theta),
                                                  y*scale, ak[2]+z*scale+np.zeros(sides))))
                mesh, uv = _loft_tube(rings, True, True)
                if mesh.volume < 0: mesh.invert()
                parts.append((region,mesh,uv))
            shoe_mesh(.025,.008,'boot')
            # Broad horizontal sole with flat underside.
            shoe_mesh(.018,.012,'sole')
            # Tread blocks overlap the outsole. Fit them to the
            # changing width of the sole and keep their bottoms on the floor.
            for z in (-.050,-.031,-.012,.045,.064,.083,.102,.121,.140):
                w = np.interp(z, zs, widths)*.93
                tread = trimesh.creation.box(extents=(2*w*scale,.011*scale,.013*scale))
                tread.apply_translation([ak[0],.0055*scale,ak[2]+z*scale])
                parts.append(('sole', tread, np.full((len(tread.vertices),2),.5)))
            add_tube('boot',[ak+[0,.005*scale,0],ak+[0,.055*scale,0],ak+[0,.105*scale,0]],[(.046*scale,.046*scale),(.045*scale,.045*scale),(.042*scale,.043*scale)],n)
            # Crossed laces follow the interpolated upper surface of the boot.
            for z_eye in (.036,.065,.094,.123):
                width=np.interp(z_eye,zs,widths)
                top=np.interp(z_eye,zs,tops)
                for x_eye in (-.021,.021):
                    y_eye=.025+(top-.025)*math.sqrt(max(0,1-(x_eye/width)**2))
                    add_ellipsoid('metal',[ak[0]+x_eye*scale,(y_eye+.0005)*scale,ak[2]+z_eye*scale],(.003*scale,.0018*scale,.003*scale),1)
            for q in range(3):
                z0=.036+.029*q
                z1=z0+.028
                for flip in (-1,1):
                    coords=[]
                    for t in np.linspace(0,1,5):
                        z=z0*(1-t)+z1*t
                        x=flip*(.021-.042*t)
                        top=np.interp(z,zs,tops)
                        width=np.interp(z,zs,widths)
                        y=.025+(top-.025)*math.sqrt(max(0,1-(x/width)**2))
                        coords.append([ak[0]+x*scale,(y+.0005)*scale,ak[2]+z*scale])
                    add_tube('lace',coords,[(.0023*scale,.0023*scale)]*len(coords),8)
        else:
            center=ak+np.array([0,-.025,.055])*h/1.7
            add_ellipsoid('skin',center,(.045*h/1.7,.036*h/1.7,.100*h/1.7),2)
        for index in range(first_arm, len(parts)):
            parts[index][1].metadata["binding"] = ("arm_" if index < first_leg else "leg_") + side
    return parts

"""Generate local facial color and surface maps in the head UV space."""
from __future__ import annotations

from importlib.resources import files

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from img_sculptor.anatomy.head import _template
from img_sculptor.anatomy.materials import _skin_base_rgb


def _bump(x, y, cx, cy, sx, sy):
    return np.exp(-((x-cx)/sx)**2 - ((y-cy)/sy)**2)


def _lip_fields(x, y, fine, broad):
    """Approximate vermilion regions in the hm08 face chart.

    The upper and lower visible lip loops occupy different chart bands,
    separated by the folded inner mouth. Masks vanish outside the mouth so
    their treatment cannot affect cheeks or chin.
    """
    u = np.abs(x)
    width = np.clip((40-u)/7, 0, 1)
    # The peaks follow the upper lip bow and the lower lip's curved outline.
    upper_center = 410.0 + 2.8*(u/35)**2 - 1.3*np.exp(-((u-10)/7)**2)
    lower_center = 441.0 - 3.5*(u/35)**2
    upper = width*np.exp(-((y-upper_center)/5.6)**2)
    lower = width*np.exp(-((y-lower_center)/6.8)**2)
    in_bounds = np.clip((y-397)/3, 0, 1)*np.clip((452-y)/3, 0, 1)
    upper *= in_bounds
    lower *= in_bounds
    # Short irregular folds fan out from the opening, with a finer second scale.
    phase = x*(1.68 + .009*(y-425)) + .68*np.sin(x*.47) + .75*fine
    creases = (np.sin(phase) + .42*np.sin(2.13*phase + .5*broad)) / 1.42
    return upper, lower, creases*(upper+lower)


def _folds(x, y, age, fine, broad):
    """Tapered lid folds, outer canthal lines and nasolabial furrows in UV space."""
    u = np.abs(x)
    noise = .24*fine + .48*broad
    outside = _bump(u, y, 109, 287, 17, 15)
    fan = sum(np.exp(-((y-284-slope*(u-89)+noise)/.94)**2)
              for slope in (-.36, .045, .48))
    arc = 306 - .011*(u-69)**2 - .12*(u-69)
    lid = np.exp(-((y-arc+.55*noise)/1.45)**2)*np.exp(-((u-69)/21)**4)
    curve = 29+.51*(y-367)-.003*(y-367)**2
    fold = np.exp(-((u-curve+noise)/2.3)**2-((y-395)/28)**2)
    return (.25+.75*age)*(.68*outside*fan + lid + .78*fold)


def _facial_relief(x, y, age, fine, broad):
    """Shallow age-dependent orbital and perioral contours in face-chart units.

    The features are synthetic and intentionally fade at the lid opening and
    lip seam. Noise perturbs each curve instead of adding parallel stripes.
    """
    u = np.abs(x)
    variation = .30*broad + .15*fine
    lid_band = np.clip((u-47)/7, 0, 1)*np.clip((97-u)/8, 0, 1)
    upper = 265. - .010*(u-69)**2 - .035*(u-69)
    crease = lid_band*np.exp(-((y-upper+variation)/2.0)**2)
    # Very shallow trough below the eyelid merges into the cheek.
    under = 313. + .012*(u-64)**2 + .05*(u-64)
    trough = np.exp(-((y-under+variation)/2.8)**2-((u-67)/30)**4)
    # The fold curves around the nose and fades before the lip corner.
    fold_x = 30+.48*(y-367)-.0028*(y-367)**2
    nasolabial = np.exp(-((u-fold_x+variation)/2.4)**2-((y-391)/26)**4)
    # Short mouth-corner depression, fading over the lower cheek.
    corner = np.exp(-((u-45+variation)/3.0)**2-((y-443)/12)**4)
    strength = .25+.75*np.clip(age,0,1)
    indent = strength*(.55*crease + .35*trough + .48*nasolabial + .25*corner)
    return indent


def _relief_tile(size):
    """Filter the high-frequency height sample before reducing its resolution."""
    with files("img_sculptor").joinpath("resources/skin_relief.npz").open("rb") as stream:
        with np.load(stream, allow_pickle=False) as data:
            tile = data["relief"].astype(np.float32)
    if size < 4096:
        tile = gaussian_filter(tile, .45*4096/size, mode="wrap")
    return tile


def _skin_relief(tile, x, y, phase):
    """Blend two orientations in continuous chart space, independent of strip size."""
    # Vary sampling direction gradually across the face and offset both
    # samples with the skin seed. No grid of identical cheek patches.
    u = x*6.7 + 11*np.sin(y*.049) + phase[0]
    v = y*7.9 + 14*np.sin(x*.042) + phase[1]
    a = map_coordinates(tile, [v, u], order=1, mode="grid-wrap")
    b = map_coordinates(tile, [.82*v+.64*u, .82*u-.64*v], order=1, mode="grid-wrap")
    blend = .5+.28*np.sin(.062*x+.041*y)
    return (blend*a+(1-blend)*b) / np.sqrt(blend**2 + (1-blend)**2)


def _noise_image(seed, width, blur=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((width, width)).astype(np.float32)
    if blur:
        data = gaussian_filter(data, blur)
    data = (data - data.mean()) / max(float(data.std()), 1e-8)
    return Image.fromarray(np.clip(128 + data * 24, 0, 255).astype(np.uint8))


def _pore_image(seed):
    """Continuous height sampled from seeded pore sites with pits and rims."""
    rng = np.random.default_rng(seed)
    width = 3072
    sites = rng.random((width, width), dtype=np.float32) < 0.022
    distance = distance_transform_edt(~sites).astype(np.float32)
    # Modulate pore sizes over the surface instead of giving every site the
    # same radius. The depressions are shallow and their rims remain subtle.
    radius = _noise_image(seed+11, 384, .55).resize((width, width), Image.Resampling.BILINEAR)
    varied = .82 + np.asarray(radius, dtype=np.float32)/640
    distance /= varied
    height = -.86*np.exp(-(distance/.8)**2) + .08*np.exp(-((distance-1.35)/.55)**2)
    height = gaussian_filter(height, .35)
    return Image.fromarray(np.clip(128 + height*112, 0, 255).astype(np.uint8))


def _brow_image(size, seed):
    """Draw short, overlapping, tapered strokes along both eyebrow arches."""
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    scale_x, scale_y = size / 700, size / 576
    for side in (-1, 1):
        for _ in range(1050):
            q = rng.beta(1.4, 1.4)*1.9-.95
            x = 76+53*q
            y = 249-10*(1-q*q)-4*q + rng.normal(0, 2.3)
            length = rng.uniform(3., 13.)*(.5+.5*(1-abs(q)))
            direction = rng.uniform(.18, .50) + .21*q
            curve = rng.uniform(-.12, .12)
            strength = int(rng.uniform(95, 240)*(1-.35*abs(q)))
            for j in range(5):
                t0, t1 = j/5, (j+1)/5
                def point(t):
                    return ((350 + side*(x + length*direction*t))*scale_x,
                            (y-length*t + curve*length*t*t)*scale_y)
                width = max(1, round((1.0-t0*.8)*size/1800))
                draw.line((point(t0), point(t1)), fill=max(1, int(strength*(1-t0*.65))), width=width)
    return image


def _freckle_image(size, seed):
    """A few irregular marks clustered around the nose and cheeks."""
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    for _ in range(65):
        # An asymmetric, lightly populated distribution avoids an identical
        # scattering pattern on the two sides of a face.
        cx = 350+rng.normal(0, 80)
        cy = rng.normal(341, 26)
        radius = rng.uniform(.15, .55)
        rx, ry = radius*size/700, radius*rng.uniform(.65, 1.3)*size/576
        cx, cy = cx*size/700, cy*size/576
        draw.ellipse((cx-rx, cy-ry, cx+rx, cy+ry), fill=int(rng.uniform(25, 90)))
    return image


def _vessel_image(seed):
    """Sparse, faint branching color variations in the cheek chart."""
    image = Image.new("L", (1400, 1152))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    for side in (-1, 1):
        for _ in range(13):
            x = 350 + side*rng.uniform(53, 130)
            y = rng.uniform(326, 372)
            angle = rng.uniform(-1.4, 1.4)
            length = rng.uniform(4., 14.)
            wobble = rng.uniform(-.3, .3)
            curve = []
            for t in np.linspace(0, 1, 9):
                curve.append((2*(x+side*(length*t*np.cos(angle)+wobble*length*t*t)),
                              2*(y+length*t*np.sin(angle)+1.1*np.sin(4*t+angle))))
            intensity = int(rng.uniform(16, 37))
            draw.line(curve, fill=intensity, width=2)
            branch = curve[4]
            draw.line((branch, (branch[0]+side*length*.5, branch[1]+rng.uniform(-5, 5))),
                      fill=max(1, intensity//2), width=1)
    return image.filter(ImageFilter.GaussianBlur(1.25))


def _resize_strip(image, size, first, last):
    """Resample an image without allocating its full high-resolution copy."""
    top = first * image.height / size
    bottom = last * image.height / size
    return np.asarray(image.resize((size, last-first), Image.Resampling.BICUBIC,
                                   box=(0, top, image.width, bottom)), dtype=np.float32)


def generate_face_maps(genome, size=4096, seed=42, template="auto", *, pigment_source=None):
    """Return seven PIL maps aligned to the existing face UV layout.

    Size is the edge length from 128 through 8192. The default source is the
    packaged CC0 pigment template. A supplied RGB uint8 array can replace it
    without changing the UV convention. A non-auto template name requires a
    supplied pigment source, selected by the caller.

    Melanin, hemoglobin and pigment are relative synthetic variation maps,
    not measurements of physical concentrations. Height is centered on 128.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 128 <= size <= 8192:
        raise ValueError("Face texture size must be an integer from 128 to 8192.")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32 - 100:
        raise ValueError("The seed must be an integer from 0 through 4294967195.")
    if not isinstance(template, str) or not template:
        raise ValueError("The template name must be a nonempty string.")
    if template != "auto" and pigment_source is None:
        raise ValueError("A named face template requires a pigment source.")
    source = _template()["pigment"] if pigment_source is None else np.asarray(pigment_source)
    if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8 or min(source.shape[:2]) < 2:
        raise ValueError("Pigment source must be an RGB uint8 array at least 2 by 2.")
    source = Image.fromarray(source, "RGB")
    pores = _pore_image(seed) if genome.pore_detail else None
    relief = _relief_tile(size) if genome.pore_detail else None
    phase = np.random.default_rng(seed+6).uniform(0, 512, 2).astype(np.float32)
    coarse = _noise_image(seed+1, 64, .8)
    fine = _noise_image(seed+2, 512, .6)
    blotches = _noise_image(seed+3, 160, 1.0)
    mottling = _noise_image(seed+8, 256, .7)
    brows = _brow_image(size, seed+4)
    freckles = _freckle_image(size, seed+5)
    vessels = _vessel_image(seed+7)

    output = {k: Image.new(mode, (size, size)) for k, mode in (
        ("albedo", "RGB"), ("normal", "RGB"), ("roughness", "L"),
        ("height", "L"), ("melanin", "L"), ("hemoglobin", "L"), ("pigment", "L"))}
    skin = _skin_base_rgb(genome)
    signed_x = ((np.arange(size, dtype=np.float32)/(size-1)-.5)*700)[None, :]
    x = np.abs(signed_x)
    age = float(np.clip((genome.age_years-20)/65, 0, 1))

    # One-row overlap makes finite differences continuous at strip boundaries.
    for first in range(0, size, 128):
        last = min(size, first+128)
        lo, hi = max(0, first-1), min(size, last+1)
        y = np.arange(lo, hi, dtype=np.float32)[:, None] * (576/(size-1))
        h = hi-lo
        src = _resize_strip(source, size, lo, hi)
        c = (_resize_strip(coarse, size, lo, hi)-128)/24
        f = (_resize_strip(fine, size, lo, hi)-128)/24
        b = (_resize_strip(blotches, size, lo, hi)-128)/24
        m = (_resize_strip(mottling, size, lo, hi)-128)/24
        pore = 0.
        if pores is not None:
            sites = (_resize_strip(pores, size, lo, hi)-128)/112
            pore = .42*sites + .50*_skin_relief(relief, signed_x, y, phase)
        brow = np.asarray(brows.crop((0, lo, size, hi)), dtype=np.float32)/255
        freckles_part = np.asarray(freckles.crop((0, lo, size, hi)), dtype=np.float32)/255
        vessel = _resize_strip(vessels, size, lo, hi)/255

        nose = _bump(x,y,0,340,42,75)
        cheek = _bump(x,y,110,340,65,67)
        forehead = _bump(x,y,65,190,100,80)
        chin = _bump(x,y,0,475,58,36)
        orbital = _bump(x,y,76,288,58,38)
        mouth = _bump(x,y,0,420,48,24)
        skin_area = np.clip(1-.92*mouth-.74*orbital, .05, 1)
        density = np.clip((.45+.75*nose+.32*cheek+.1*forehead)*skin_area, 0, 1.4)
        coarse_crease = np.sin(y*.38 + 1.1*np.sin(x*.028))
        fine_crease = np.sin(y*.86 + x*.08 + .3*np.sin(x*.13))
        wrinkle = (.045+.11*age)*coarse_crease*(_bump(x,y,0,202,110,24)
                    + .60*_bump(x,y,145,300,52,34))
        wrinkle += .028*fine_crease*_bump(x,y,110,340,70,55)*skin_area
        micro_lines = np.sin(y*1.7 + signed_x*.31 + f*.8)*np.sin(signed_x*.12 + b*.7)
        wrinkle += .013*micro_lines*skin_area
        lip_upper, lip_lower, lip_lines = _lip_fields(signed_x, y, f, b)
        lip_surface = np.clip(lip_upper+lip_lower, 0, 1)
        wrinkle += .145*lip_lines
        folds = _folds(signed_x, y, age, f, b)
        wrinkle -= .14*folds
        facial_relief = _facial_relief(signed_x, y, age, f, b)
        wrinkle -= .065*facial_relief
        pore_strength = np.clip(.72 + .16*f + .07*b, .3, 1.1)
        height = np.clip(pore*density*.38*pore_strength*float(genome.pore_detail) + wrinkle, -.9, .9)
        dy, dx = np.gradient(height)
        dx *= size / 1536
        dy *= size / 1536
        normal = np.stack((-dx, -dy, np.ones((h,size), dtype=np.float32)), axis=-1)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)

        mel = np.clip(.25 + .48*float(genome.skin_melanin) + .035*c + .014*b
                      + .008*m*skin_area, 0, 1)
        hemo = np.clip(.35 + .12*cheek + .06*nose + .05*chin + .025*c
                       + .09*vessel*skin_area, 0, 1)
        marks = np.clip((b-1.35)*.18, 0, .35)*skin_area
        pigment = np.clip(.42 + .055*c + .025*f + .014*m*skin_area
                          + marks + .55*freckles_part*skin_area, 0, 1)
        fade = np.clip((326-x)/45, 0, 1)*np.clip((548-y)/44, 0, 1)
        color = skin + (src * (skin / [231,194,169]) - skin)*fade[...,None]
        color += (c*2.0+f*1.8+b*1.2)[...,None]*[1.0,.76,.65]
        color += (hemo-.35)[...,None]*[18,-2,-4]
        # The faint color network stays in the albedo and relative blood
        # field. It is a synthetic prior, not recovered from the reference.
        color += (vessel*skin_area)[...,None]*[11,-11,-9]
        color -= (mel-(.25+.48*float(genome.skin_melanin)))[...,None]*[14,10,7]
        color -= (pigment-.42)[...,None]*[8,5,3]
        color -= marks[...,None]*[23,20,18]
        color -= (freckles_part*skin_area)[...,None]*[50,38,28]
        # Blend the template pigment gently toward a skin-dependent lip
        # tone. Fine, uneven creases add variation without a lipstick edge.
        lip_target = skin*[.98, .83, .82] + [2., 0., 0.]
        lip_mix = .32*lip_surface
        color = color*(1-lip_mix[...,None]) + lip_mix[...,None]*lip_target
        color += lip_lines[...,None]*[7.5,5.0,4.5]
        color -= folds[...,None]*[10,12,11]
        color -= facial_relief[...,None]*[6,6,5]
        # Keep the same landmark treatment as the original head painter.
        # The source bitmap includes eyes and an open mouth, while the
        # model uses separate eye geometry and a narrow oral opening.
        for cx, cy, sx, sy, tint in (
            (101,340,55,47,(9,-3,-3)), (73,285,45,23,(-19,-21,-18)),
            (66,313,37,13,(-9,-10,-8)), (77,245,55,20,(-20,-19,-16)),
            (0,352,29,24,(5,-3,-4)), (0,372,27,8,(-13,-15,-12)),
            (0,421,50,18,(-4,-6,-8)), (0,472,34,15,(-10,-11,-9)),
        ):
            color += _bump(x,y,cx,cy,sx,sy)[...,None]*tint
        mouth_line = np.exp(-((y-427)/6)**2 - (x/37)**4)
        color *= 1-.34*mouth_line[...,None]
        # Follow the external hm08 lid UVs. The inner corner and the moist
        # lower rim have a warmer tint and a tighter reflection than skin.
        lid = np.clip((x-45)/6, 0, 1)*np.clip((94-x)/7, 0, 1)
        upper = 275.5 + .017*(x-68)**2 - .047*(x-68)
        lower = 293.5 - .014*(x-68)**2 - .084*(x-68)
        tear = _bump(x,y,50,287.8,4.1,2.8)
        waterline = lid*np.exp(-((y-lower)/1.65)**2)
        crease = lid*np.exp(-((y-upper+11)/1.9)**2)
        roots = lid*np.exp(-((y-upper)/1.75)**2)
        color += tear[...,None]*[13,7,7] + waterline[...,None]*[9,2,2]
        color -= crease[...,None]*[13,13,11] + roots[...,None]*[35,32,27]
        q = (x-76)/53
        line = 249-10*(1-q*q)-4*q
        brow_base = np.exp(-((y-line)/(5.3-2.5*np.clip(q,-1,1)))**2)
        brow_base *= np.clip((1-abs(q))*5,0,1)*.65
        color = color*(1-brow_base[...,None]) + brow_base[...,None]*[32,22,19]
        color = color*(1-brow[...,None]*.70) + brow[...,None]*.70*[38,25,20]
        rough = np.clip(.53 + .021*c + .016*f + .006*m*skin_area -.10*nose -.07*mouth + .025*cheek
                        - .035*pore*density*float(genome.pore_detail) + .014*lip_lines
                        - .08*lip_surface - .035*lip_lower + .032*folds
                        - .22*tear - .19*waterline, .18, .78)

        take = slice(first-lo, last-lo)
        parts = {
            "albedo": np.clip(color[take], 0, 255).astype(np.uint8),
            "normal": np.clip((normal[take]*.5+.5)*255, 0, 255).astype(np.uint8),
            "roughness": (rough[take]*255).astype(np.uint8),
            "height": np.clip(128+height[take]*126, 0, 255).astype(np.uint8),
            "melanin": (mel[take]*255).astype(np.uint8),
            "hemoglobin": (hemo[take]*255).astype(np.uint8),
            "pigment": (pigment[take]*255).astype(np.uint8),
        }
        for key, pixels in parts.items():
            output[key].paste(Image.fromarray(pixels), (0, first))
    return output

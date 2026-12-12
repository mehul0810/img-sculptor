"""Extract selected right-leg points from the pinned MIT-licensed Rajagopal copy."""
from pathlib import Path
import hashlib,xml.etree.ElementTree as ET,pprint,sys
src=Path(sys.argv[1]); output=Path(sys.argv[2])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='2c56abe2115126c6da2e438125c5ed8de18d55d3e2d22dd84a4e56181282f614'
root=ET.parse(src).getroot()
names=['recfem','vaslat','vasmed','vasint','bflh','bfsh','semiten','semimem','gasmed','gaslat','soleus']
groups={}
for name in names:
 e=next(e for e in root.iter() if e.attrib.get('name')==name+'_r' and e.tag.endswith('Muscle'))
 points=[]
 for node in e.iter():
  if node.tag.endswith('PathPoint'):
   if node.tag!='PathPoint':
    raise ValueError(f'{name}: unsupported {node.tag}')
   body=node.findtext('body')
   coord=[float(x) for x in node.findtext('location').split()]
   assert body in ['pelvis','femur_r','tibia_r','patella_r','calcn_r']
   points.append((body,coord))
 assert len(points)>=2
 groups[name]=points
header='''"""Joint-scaled resting path points from Stanford's Rajagopal model.

Copyright (c) 2015 Stanford University. The pinned source model is MIT
licensed, per https://github.com/keenon/nimblephysics/blob/c405b056fc35068027e03e0c384e84e12870b475/LICENSE
Model: https://github.com/keenon/nimblephysics/blob/c405b056fc35068027e03e0c384e84e12870b475/python/nimblephysics/models/rajagopal_data/Rajagopal2015.osim
Source SHA256: 2c56abe2115126c6da2e438125c5ed8de18d55d3e2d22dd84a4e56181282f614

These are attachment/guide points from the right side, mirrored and scaled
to the requested figure. This approximation ignores OpenSim wrap objects,
joint-dependent moving paths, subject-specific anatomy, and muscle volumes.
It is not a replacement for the OpenSim kinematic model.
"""
import numpy as np

# Path point positions in source body-local coordinates, meters.
POINTS = '''
body='''


def paths(lm, side):
    """Return original muscle name to Nx3 path in fitted world coordinates.

    The input landmarks use Y up, +Z forward, and +X toward the left side.
    Each path follows proximal to distal source order. The knee and ankle
    attachment reference frames are approximations, evaluated at neutral
    zero angles. The generated limbs may use other default poses.
    """
    if side not in ('L', 'R'):
        raise ValueError('Side must be L or R')
    sign = 1 if side == 'L' else -1
    hip,knee,ankle=(np.asarray(lm.joints[n+'_'+side], dtype=float) for n in ('hip','knee','ankle'))

    def basis(a,b):
        up = a-b
        length = np.linalg.norm(up)
        if length < .05:
            raise ValueError('Degenerate limb segment')
        up /= length
        # Keep anatomical lateral fixed while adapting to the leg direction.
        lateral=np.array([1.,0.,0.])
        lateral-=np.dot(lateral,up)*up
        lateral/=np.linalg.norm(lateral)
        forward=np.cross(lateral,up)
        return length, lateral,up,forward

    upper,lat_u,up_u,forward_u=basis(hip,knee)
    lower,lat_l,up_l,forward_l=basis(knee,ankle)
    upper_scale=upper/.40796
    lower_scale=lower/.4
    # The source joint child frames have the following offsets (meters).
    hip_parent=np.array([-.056276,-.07849,.07726])
    knee_child=np.array([-.00808954,-.0035348,-.00148474])
    ankle_to_calc=np.array([-.04877,-.04195,.00792])
    patella_translation=np.array([.0524,-.0108,.00275])
    patella_angle=.00113686
    cp,sp=np.cos(patella_angle),np.sin(patella_angle)
    patella_rot=np.array([[cp,-sp,0],[sp,cp,0],[0,0,1]])

    def convert(point, origin, scale, lat, up, forward):
        # OpenSim X is forward, Y is up and Z points to the right.
        return origin+scale*(point[0]*forward+point[1]*up+sign*point[2]*lat)

    result={}
    for name, points in POINTS.items():
        path=[]
        for body, data in points:
            p=np.asarray(data)
            if body == 'pelvis':
                value=convert(p-hip_parent, hip, upper_scale,lat_u,up_u,forward_u)
            elif body == 'femur_r':
                value=convert(p, hip, upper_scale,lat_u,up_u,forward_u)
            elif body == 'tibia_r':
                value=convert(p-knee_child, knee, lower_scale,lat_l,up_l,forward_l)
            elif body == 'patella_r':
                value=convert(patella_translation+patella_rot@p,knee,upper_scale,lat_u,up_u,forward_u)
            elif body == 'calcn_r':
                value=convert(ankle_to_calc+p,ankle,lower_scale,lat_l,up_l,forward_l)
            else:
                raise ValueError('Unexpected source body '+body)
            path.append(value)
        result[name]=np.asarray(path)
    return result
'''
output.write_text(header+pprint.pformat(groups,sort_dicts=False,width=110)+body)
print('names',names,'total source points',sum(map(len,groups.values())))

"""Joint-scaled resting path points from Stanford's Rajagopal model.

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
POINTS = {'recfem': [('pelvis', [-0.024, -0.0388, 0.0933]),
            ('patella_r', [0.01, 0.049, 0.0007]),
            ('patella_r', [0.0121, 0.0437, -0.001]),
            ('patella_r', [0.005, 0.00247, 3e-05]),
            ('tibia_r', [0.0326, -0.06312, -0.00047])],
 'vaslat': [('femur_r', [0.0048, -0.1854, 0.0349]),
            ('femur_r', [0.0269, -0.2591, 0.0409]),
            ('patella_r', [0.0103, 0.0423, 0.0141]),
            ('patella_r', [0.005, 0.00247, 0.00733]),
            ('tibia_r', [0.03254, -0.06338, 0.00511])],
 'vasmed': [('femur_r', [0.014, -0.2099, 0.0188]),
            ('femur_r', [0.0356, -0.2769, 0.0009]),
            ('patella_r', [0.0063, 0.0445, -0.017]),
            ('patella_r', [0.005, 0.00247, -0.0085]),
            ('tibia_r', [0.0319, -0.06357, -0.00678])],
 'vasint': [('femur_r', [0.029, -0.1924, 0.031]),
            ('femur_r', [0.0335, -0.2084, 0.0285]),
            ('patella_r', [0.0058, 0.048, -0.0006]),
            ('patella_r', [0.005, 0.00247, -0.00039]),
            ('tibia_r', [0.03257, -0.0632, 0.00043])],
 'bflh': [('pelvis', [-0.104, -0.1191, 0.0586]),
          ('tibia_r', [-0.0337, -0.035, 0.0253]),
          ('tibia_r', [-0.0287, -0.0455, 0.0303])],
 'bfsh': [('femur_r', [0.005, -0.2111, 0.0234]), ('tibia_r', [-0.0301, -0.0419, 0.0318])],
 'semiten': [('pelvis', [-0.1038, -0.1253, 0.0515]),
             ('tibia_r', [-0.0312, -0.0508, -0.0229]),
             ('tibia_r', [0.0019, -0.0773, -0.0117])],
 'semimem': [('pelvis', [-0.0987, -0.114, 0.0614]), ('tibia_r', [-0.029, -0.0417, -0.0196])],
 'gasmed': [('femur_r', [0.008, -0.3788, -0.0208]), ('calcn_r', [0.0044, 0.031, -0.0053])],
 'gaslat': [('femur_r', [-0.003, -0.3814, 0.0277]), ('calcn_r', [0.0044, 0.031, -0.0053])],
 'soleus': [('tibia_r', [-0.0076, -0.0916, 0.0098]), ('calcn_r', [0.0044, 0.031, -0.0053])]}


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

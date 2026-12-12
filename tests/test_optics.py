"""Optical approximations use bounded, local, measurable transport."""
import numpy as np
import pytest
import trimesh
from img_sculptor.pipeline.path_tracer import _refract, _iris_coordinates
from img_sculptor.anatomy.head import _eyes, _shape
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome


def test_snell_law_and_normal_incidence():
    angles=np.radians([0,20,50,70])
    direction=np.column_stack((np.sin(angles),np.zeros(4),-np.cos(angles)))
    normal=np.tile([0.,0.,1.],(4,1))
    refracted, reflection=_refract(direction,normal,1/1.376)
    np.testing.assert_allclose(np.linalg.norm(refracted,axis=1),1,atol=1e-12)
    np.testing.assert_allclose(refracted[:,0],np.sin(angles)/1.376,atol=1e-12)
    np.testing.assert_allclose(reflection[0],((1-1.376)/(1+1.376))**2)
    assert np.all(np.diff(reflection)>0)


def test_iris_shift_depends_on_view_and_is_limited_to_cornea():
    triangle=np.tile(np.array([[-.01,-.01,0],[.01,-.01,0],[-.01,.01,0]])[None],(3,1,1))
    uv=np.tile(np.array([[0,0],[1,0],[0,1]])[None],(3,1,1))
    coords=np.array([[.5,.5],[.5,.5],[.8,.8]])
    normals=np.tile([0.,0.,1.],(3,1))
    direction=np.array([[0,0,-1.],[.5,0,-np.sqrt(.75)],[.5,0,-np.sqrt(.75)]])
    changed,reflection=_iris_coordinates(direction,normals,triangle,uv,coords)
    np.testing.assert_allclose(changed[0],coords[0],atol=1e-12)
    assert .001 < changed[1,0]-coords[1,0] < .1
    np.testing.assert_array_equal(changed[2],coords[2])
    assert reflection[0] > 0 and reflection[2] == 0


def test_lower_tear_meniscus_is_integrated_into_watertight_eyes():
    genome=AnatomyGenome()
    lm=compute_landmarks(genome)
    eye=_eyes(lm,genome,{},96)
    assert eye.is_watertight and eye.body_count==2
    sphere=trimesh.creation.icosphere(subdivisions=5)
    direction=sphere.vertices.copy()
    base=[]
    for sign in (-1,1):
        points=direction*[.142,.142,.142]+[sign*.30775,7.28415,1.24535]
        points[:,2]+=.014*np.maximum(direction[:,2],0)**20
        base.append(_shape(points,lm,genome,{},eyeball=True))
    distance=np.linalg.norm(eye.vertices-np.vstack(base),axis=1)
    assert distance.max() < .0003
    assert np.count_nonzero(distance > .00004) > 10
    assert np.count_nonzero(distance > 1e-9) < len(distance)//6
    assert np.isfinite(eye.visual.uv).all()


def test_diffusion_only_receives_skin_and_preserves_material_boundary(monkeypatch):
    from PIL import Image
    import img_sculptor.pipeline.path_tracer as tracer
    skin=trimesh.creation.box(extents=(.9,1.,.2))
    skin.apply_translation([-.55,0,0])
    skin.metadata['face_material']=True
    coat=trimesh.creation.box(extents=(.9,1.,.2))
    coat.apply_translation([.42,0,0])
    uv=np.tile([.5,.5],(len(skin.vertices),1))
    material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB',(4,4),(150,100,80)))
    for mesh in (skin,coat):
        mesh.visual=trimesh.visual.TextureVisuals(uv=uv,material=material)
    seen=[]
    original=tracer._diffuse_skin
    def inspect(image,mask,depth,ppm,strength,**kwargs):
        seen.append(mask.copy())
        return original(image,mask,depth,ppm,strength,**kwargs)
    monkeypatch.setattr(tracer,'_diffuse_skin',inspect)
    tracer.render_path_traced([skin,coat],(100,100,100),0,(64,64),samples=1)
    assert len(seen)==1 and seen[0].any()
    assert seen[0][32,32] and not seen[0][32,62]

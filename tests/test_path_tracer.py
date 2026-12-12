import numpy as np
import pytest
import trimesh
from PIL import Image

from img_sculptor.pipeline.path_tracer import _BVH, _brdf, render_path_traced


def test_intersection_finds_nearest_triangle_and_respects_shadow_distance():
    triangle = np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]])
    second = triangle.copy(); second[:,2] = -1
    tree = _BVH(np.array([second,triangle]), leaf_size=1)
    origins = np.array([[0.,0.,2.],[3.,0.,2.],[0.,0.,2.]])
    dirs = np.tile([0.,0.,-1.], (3,1))
    distance, hit, bary = tree.intersect(origins, dirs, np.array([10.,10.,1.]))
    assert hit.tolist() == [1,-1,-1]
    assert distance[0] == pytest.approx(2.)
    assert np.all(bary[0] >= 0) and bary[0].sum() <= 1


def test_direct_brdf_is_finite_and_obeys_light_side():
    color = np.tile([.6,.4,.3], (2,1))
    normal = np.tile([0.,0.,1.], (2,1))
    view = normal.copy()
    light = np.array([[0.,0.,1.],[0.,0.,-1.]])
    result = sum(_brdf(color, normal, view, light, np.array([.5,.5]), np.zeros(2)))
    assert np.all(np.isfinite(result)) and np.all(result >= 0)
    assert np.all(result[0] > 0) and np.all(result[1] == 0)


def test_render_is_deterministic_and_uses_material_color():
    sphere = trimesh.creation.icosphere(subdivisions=2)
    uv = np.tile([.3,.4], (len(sphere.vertices),1))
    def render(color):
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB',(4,4),color),
                                                       roughnessFactor=.5, metallicFactor=0)
        sphere.visual = trimesh.visual.TextureVisuals(uv=uv,material=material)
        return np.asarray(render_path_traced([sphere],(100,100,100),0,(48,48),samples=4,seed=4))
    red = render((220,25,25))
    assert np.array_equal(red,render((220,25,25)))
    blue = render((25,25,220))
    assert red[24,24,0] > red[24,24,2]
    assert blue[24,24,2] > blue[24,24,0]
    assert not np.array_equal(red, blue)


def test_rejects_unbounded_inputs():
    mesh = trimesh.creation.box()
    for size,samples in [((8,100),1),((3000,100),1),((32,32),0),((32,32),129)]:
        with pytest.raises(ValueError):
            render_path_traced([mesh],(0,0,0),0,size,samples=samples)


def test_diffuse_filter_preserves_albedo_and_does_not_cross_depth_edges():
    from img_sculptor.pipeline.path_tracer import _denoise_diffuse
    # Identical illumination with different albedos is unchanged.
    albedo = np.ones((9, 9, 3), dtype=float)*.35
    albedo[::2,::2,:] = .65
    normal = np.broadcast_to([0.,0.,1.], albedo.shape)
    depth = np.ones((9,9))
    count = np.ones((9,9))
    image = albedo*.3
    result = _denoise_diffuse(image,albedo,normal,depth,count)
    np.testing.assert_allclose(result,image,atol=1e-8)
    # A deep gap limits illumination exchange, even when colors match.
    albedo[:] = .5
    image[:] = 0
    image[:,:4] = .5
    depth[:,4:] += .2
    result = _denoise_diffuse(image,albedo,normal,depth,count)
    assert result[4,5,0] < 1e-7
    assert result[4,3,0] > .49


def test_empty_triangles_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        render_path_traced([trimesh.Trimesh()],(1,2,3),0,(32,32),samples=1)

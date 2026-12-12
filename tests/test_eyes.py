"""Eye texture and geometry retain the local GLB material and rig contract."""
import numpy as np
import trimesh

from img_sculptor.anatomy.head import _eyes
from img_sculptor.anatomy.materials import create_eye_material
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.pipeline.glb_skinner import _read_glb


def test_eye_material_is_reproducible_and_responds_to_requested_hue():
    hazel = create_eye_material(AnatomyGenome(iris_hue="hazel"))
    repeated = create_eye_material(AnatomyGenome(iris_hue="hazel"))
    blue = create_eye_material(AnatomyGenome(iris_hue="blue"))
    first = np.asarray(hazel.baseColorTexture)
    second = np.asarray(blue.baseColorTexture)
    assert first.shape == (1024, 1024, 3)
    assert np.array_equal(first, np.asarray(repeated.baseColorTexture))
    # Centre is pupil, the annulus is coloured iris, and the outer field is
    # the sclera. Verify color responds to the user-facing hue selection.
    pupil = first[500:524, 500:524].mean(axis=(0, 1))
    iris = first[485:540, 675:700].mean(axis=(0, 1))
    blue_iris = second[485:540, 675:700].mean(axis=(0, 1))
    sclera = first[485:540, 800:825].mean(axis=(0, 1))
    assert pupil.max() < 12
    assert iris[0] > iris[2] and blue_iris[2] > blue_iris[0]
    assert sclera.min() > iris.max()
    assert hazel.roughnessFactor > 0 and hazel.metallicFactor == 0
    roughness = np.asarray(hazel.metallicRoughnessTexture)[:, :, 1]
    assert roughness[670, 512] < roughness[512, 512]


def test_eye_geometry_has_two_closed_surfaces_and_persists_after_glb_roundtrip(tmp_path):
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    low = _eyes(lm, genome, {}, 40)
    high = _eyes(lm, genome, {}, 96)
    assert high.is_volume and high.body_count == 2
    assert len(high.faces) == 4 * len(low.faces)
    assert np.isfinite(high.vertices).all()
    for sign in (-1, 1):
        uv = high.visual.uv[high.vertices[:, 0] * sign > 0]
        assert uv.min() >= 0 and uv.max() <= 1
        assert np.all(np.ptp(uv, axis=0) > .9)
    high.visual.material = create_eye_material(genome)
    glb = tmp_path / 'eyes.glb'
    glb.write_bytes(trimesh.Scene(high).export(file_type='glb'))
    doc, _ = _read_glb(glb)
    assert doc['images'][0]['mimeType'] == 'image/png'
    restored = trimesh.load(glb, force='mesh', process=False)
    assert restored.body_count == 2
    assert len(restored.faces) == len(high.faces)
    assert restored.visual.material.baseColorTexture.size == (1024, 1024)
    assert restored.visual.material.metallicRoughnessTexture.size == (1024, 1024)

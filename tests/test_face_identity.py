"""The local face prior must remain bounded and travel with its attribution."""
import numpy as np
from PIL import Image
import trimesh

from img_sculptor import cli
from img_sculptor.anatomy import face_identity
from img_sculptor.anatomy.face_maps import _folds
from img_sculptor.anatomy.head import _shape, _template
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.core.schemas import AnatomyGenome, QualityProfile
from img_sculptor.pipeline import harness
from img_sculptor.pipeline.glb_skinner import _read_glb
from img_sculptor.vision.face_fit import _LIMITS
from img_sculptor.vision.face_morph import _POINTS, _projection


CUES = dict(eye_spacing=.012, eye_height=.018, mouth_height=-.008, nose_depth=.027)


def test_prior_activation_and_invalid_cue_fallback():
    for missing in CUES:
        invalid = {**CUES, missing: float("nan")}
        residual, field = face_identity.fit_identity(invalid)
        assert field is None and residual == {k: v for k, v in CUES.items() if k != missing}
    assert face_identity.fit_identity(None) == ({}, None)
    assert face_identity.fit_identity({**CUES, "eye_height": False, "chin_depth": .04})[1] is None
    assert face_identity.fit_identity(CUES)[1] is not None


def test_scan_basis_is_bounded_symmetric_and_retains_landmark_targets():
    assert face_identity._modes().shape == (32, 81, 33, 3)
    assert not face_identity._modes().flags.writeable
    genome = AnatomyGenome()
    lm = compute_landmarks(genome)
    residual, field = face_identity.fit_identity(CUES)
    shape = _shape(_POINTS, lm, genome, residual, identity=field)
    target = _shape(_POINTS, lm, genome, CUES)
    np.testing.assert_allclose(_projection(shape)[:4], _projection(target)[:4], atol=2e-7)
    v = _template()['smooth'][:, :3]
    delta = face_identity.displacement(v, field)
    assert np.linalg.norm(delta, axis=1).max() > .005
    np.testing.assert_array_equal(delta[v[:, 2] < .54], 0)
    mirror = np.array([-1, 1, 1])
    np.testing.assert_allclose(face_identity.displacement(v*mirror, field), delta*mirror, atol=1e-6)
    for extreme in (.95, -.95):
        controls, maximum = face_identity.fit_identity(dict.fromkeys(_LIMITS, extreme))
        assert set(controls) == set(_LIMITS)
        assert all(abs(v) <= _LIMITS[k] for k, v in controls.items())
        assert np.isfinite(maximum).all()
        assert np.linalg.norm(maximum, axis=2).max() <= .0780001


def test_fold_depth_changes_with_age_and_is_local():
    x = np.array([69., 109., 0., 210.])
    y = np.array([306., 285., 190., 396.])
    young, mature = [_folds(x, y, age, 0., 0.) for age in (0., 1.)]
    assert np.all(mature[:2] > young[:2]) and np.all(mature[:2] > .4)
    assert np.all(mature[2:] < 1e-6)


def test_inferred_prior_and_license_survive_standalone_exports(tmp_path, monkeypatch):
    front = tmp_path / 'front.png'
    Image.new("RGB", (256, 320), "white").save(front)
    # Provide a controlled estimator output. The image parser is covered
    # separately by the front and side landmark tests.
    monkeypatch.setattr(harness, 'estimate_face_offsets', lambda *_, **kwargs: dict(CUES))
    pkg = tmp_path / 'asset'
    m = harness.create_asset("Fictional hiker", pkg, views={'front': front}, mode='clothed',
                             quality=QualityProfile.DRAFT)
    assert m.reference_analysis.inferred['face_shape_model'] == face_identity.MODEL
    assert 'face_shape_model' not in m.reference_analysis.observed
    assert m.provenance['face_shape']['source'] == face_identity.SOURCE
    notice = face_identity.license_text()
    assert (pkg / face_identity.NOTICE).read_text() == notice
    assert not m.quality_report.failed_gates
    for fmt in ('obj', 'glb'):
        target = tmp_path / ('separate.'+fmt)
        assert cli.main(['export', str(pkg), '--format', fmt, '--dest', str(target), '--json']) == 0
        if fmt == 'glb':
            assert _read_glb(target)[0]['asset']['copyright'] == notice
        else:
            assert '# ' + '\n# '.join(notice.splitlines()) in target.read_text()
            assert len(trimesh.load(target, force='mesh', process=False).faces) > 1000

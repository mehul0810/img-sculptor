import numpy as np
import trimesh

from img_sculptor.anatomy.clothed_fitter import fit_silhouette_deformation
from img_sculptor.vision.reference_fitter import describe_mask


def _subject():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    mesh.vertices *= [.12, .5, .1]
    mesh.vertices[:, 1] += .5
    return mesh


def _profile():
    mask = np.zeros((220, 220), dtype=bool)
    for row in range(10, 211):
        height = (210-row)/200
        radius = max(1, int(20*np.sqrt(max(0, 1-(2*height-1)**2))))
        offset = int(5*np.exp(-((height-.65)/.1)**2))
        mask[row, 110-radius+offset:111+radius+offset] = True
    # A projecting foot indicates the direction the side view faces.
    mask[194:209, 101:138] = True
    return mask


def test_side_profile_offset_is_bounded_and_shared_with_joints():
    mesh = _subject()
    profile = describe_mask("side", _profile())
    fit = fit_silhouette_deformation(mesh, {"side": profile})
    flat = fit_silhouette_deformation(mesh, {})
    assert np.max(np.abs(fit.depth_offset)) <= .018 * fit.y_span
    # The chest is shifted forward relative to the abdomen.
    assert np.interp(.65, fit.rows, fit.depth_offset) > np.interp(.45, fit.rows, fit.depth_offset)
    assert abs(np.interp(.97, fit.rows, fit.depth_offset)) < .001 * fit.y_span
    point = np.array([[0., .65, 0.]])
    assert np.isclose((fit.apply(point)-flat.apply(point))[0, 2],
                      np.interp(.65, fit.rows, fit.depth_offset))


def test_mirrored_side_views_fit_the_same_depth_and_held_out_is_ignored():
    mesh = _subject()
    profile = _profile()
    right = fit_silhouette_deformation(mesh, {"side": describe_mask("side", profile)})
    left = fit_silhouette_deformation(mesh, {"side": describe_mask("side", profile[:, ::-1])})
    np.testing.assert_allclose(right.depth_offset, left.depth_offset, atol=1e-12)
    assert np.max(np.abs(right.depth_offset)) > .001
    heldout = fit_silhouette_deformation(mesh, {"three_quarter": describe_mask("three_quarter", profile)})
    assert np.count_nonzero(heldout.depth_offset) == 0


def test_ambiguous_side_direction_does_not_guess_depth_posture():
    mesh = _subject()
    mask = _profile()
    # Remove the asymmetric foot while retaining a usable foreground.
    for row in range(194, 209):
        mask[row] = False
        mask[row, 100:121] = True
    fit = fit_silhouette_deformation(mesh, {"side": describe_mask("side", mask)})
    assert np.count_nonzero(fit.depth_offset) == 0


def test_side_direction_replays_mirrored_evidence_and_scores_equally(tmp_path, monkeypatch):
    import hashlib
    from img_sculptor.core.schemas import AnatomyGenome
    from img_sculptor.pipeline import evaluator
    from img_sculptor.pipeline.reference_evidence import write_evidence, read_evidence
    from img_sculptor.vision.reference_fitter import side_direction

    mask = _profile()
    right = describe_mask("side", mask)
    left = describe_mask("side", np.fliplr(mask))
    assert side_direction(right.mask, right.bbox) == 1
    assert side_direction(left.mask, left.bbox) == -1
    mesh = _subject()
    monkeypatch.setattr(evaluator, "render_silhouette_mask", lambda *args: mask)
    reports = []
    for name, view in (("right", right), ("left", left)):
        package = tmp_path/name
        package.mkdir()
        evidence = write_evidence(package, {"side": view}, {"side": "a" * 64})
        saved_mask = package/evidence["side"].mask
        digest = hashlib.sha256(saved_mask.read_bytes()).hexdigest()
        replayed, invalid = read_evidence(package, evidence)
        assert not invalid
        assert hashlib.sha256(saved_mask.read_bytes()).hexdigest() == digest
        assert np.array_equal(replayed["side"].mask, view.mask)
        report = evaluator.evaluate_asset(mesh, mesh, mesh, mesh, AnatomyGenome(), {}, {},
                                          package/"absent.glb", replayed)
        reports.append(report)
    assert reports[0].metrics["silhouette_ious"]["side"] == reports[1].metrics["silhouette_ious"]["side"]
    assert reports[0].metrics["face_ious"]["side"] == reports[1].metrics["face_ious"]["side"]


def test_optimizer_canonicalizes_mirrored_side_and_preserves_ambiguous_default():
    from img_sculptor.core.schemas import AnatomyGenome
    from img_sculptor.vision.reference_fitter import optimize_genome_to_silhouettes

    mask = _profile()
    genome = AnatomyGenome()
    def build(candidate):
        return candidate.muscle_mass
    # Shift the imperfect candidate nonuniformly so centering cannot erase it.
    def render(muscle, yaw, resolution):
        assert yaw == 90.
        if muscle > genome.muscle_mass:
            return mask
        altered = mask.copy()
        altered[60:150] = np.roll(altered[60:150], 8, axis=1)
        return altered

    results = []
    for source in (mask, np.fliplr(mask)):
        view = describe_mask("side", source)
        results.append(optimize_genome_to_silhouettes(genome, {"side": view}, build, render, max_iters=1))
    assert results[0].muscle_mass == results[1].muscle_mass > genome.muscle_mass

    ambiguous = mask.copy()
    for row in range(194, 209):
        ambiguous[row] = False
        ambiguous[row, 100:121] = True
    view = describe_mask("side", ambiguous)
    seen = []
    def default_render(muscle, yaw, resolution):
        seen.append(yaw)
        return ambiguous
    optimize_genome_to_silhouettes(genome, {"side": view}, build, default_render)
    assert seen and all(yaw == 90. for yaw in seen)

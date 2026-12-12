"""Exercise physical constraints, export and negative validation paths."""
import json
import numpy as np
import pytest
from PIL import Image

from img_sculptor.anatomy.panel_dynamics import cut_panels, simulate_panel
from img_sculptor.anatomy.proportions import compute_landmarks
from img_sculptor.anatomy.rig import build_rig_metadata
from img_sculptor.core.schemas import AnatomyGenome, QualityProfile
from img_sculptor.pipeline.glb_skinner import _read_glb, _write_glb
from img_sculptor.pipeline.harness import create_asset, validate_asset
from img_sculptor.pipeline.motion import PERIOD, joint_transforms, stride


def _cylinder():
    t = np.linspace(0, 2*np.pi, 16, endpoint=False)
    y = np.linspace(0, .45, 17)[:, None]
    return np.stack(np.broadcast_arrays(.07*np.sin(t), y, .07*np.cos(t)), -1)


def test_panels_seams_and_ease():
    rest = _cylinder()
    panels, (a, b, lengths, _) = cut_panels(rest, 'shell')
    assert list(panels) == ['front_R', 'front_L', 'back']
    right, left = [np.asarray(panels[k]) for k in ['front_R', 'front_L']]
    np.testing.assert_allclose(right[:, -1], left[:, 0])
    assert np.min(lengths) > 0
    assert len(set(zip(a, b))) == len(a)
    assert (15, 0) in set(zip(a, b))
    # Front width includes the ease allowance.
    assert left[0,-1,0] > np.linalg.norm(np.diff(rest[0,8:13], axis=0), axis=1).sum()


def test_gravity_and_inertia_with_moving_contact():
    rest = _cylinder()
    _, springs = cut_panels(rest, 'sleeve_L')
    pins = np.zeros(rest.shape[:2], dtype=bool)
    pins[-1] = True
    targets = np.repeat(rest[None], 24, axis=0)
    def advance(g):
        return simulate_panel(rest, targets, pins, springs, 1/60, inset=.004, travel=.012, gravity=g)
    free = advance(0.)
    hanging = advance(9.81)
    assert np.mean(hanging[-1, :-1, :, 1]-free[-1, :-1, :, 1]) < -.001
    targets[8:, :, :, 0] += .008
    result = advance(9.81)
    np.testing.assert_allclose(result[:, pins], targets[:, pins])
    assert (result[8, :-1, :, 0]-hanging[8, :-1, :, 0]).mean() < .007
    radial = rest-rest.mean(axis=1, keepdims=True)
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    assert np.min(np.sum((result-targets)*radial, axis=-1)) >= -.00400001
    assert np.max(np.linalg.norm(result-targets, axis=-1)) <= .01200001
    with pytest.raises(ValueError):
        simulate_panel(rest, targets, pins, springs, 0., inset=.004, travel=.012)


@pytest.mark.parametrize("height", [155, 176, 193])
def test_stride_contacts_belt_and_swings_clear(height):
    rig = build_rig_metadata(compute_landmarks(AnatomyGenome(height_cm=height)))
    bones = rig['bones']
    m = joint_transforms(bones, stride(bones))
    sole = []
    for name in ('ankle_L', 'ankle_R'):
        i = next(i for i,b in enumerate(bones) if b["name"] == name)
        point = np.array([bones[i]['position'][0], 0., .05, 1.])
        motion = m[:, i] @ point
        assert np.ptp(motion[:, 2]) > .20
        assert motion[:, 1].max() > .035
        sole.append(motion[:,1])
    np.testing.assert_allclose(np.minimum(*sole), np.zeros(PERIOD), atol=1e-6)


def test_simulated_package_reopens_and_detects_missing_clip_and_trace(tmp_path, monkeypatch):
    from img_sculptor.pipeline import path_tracer
    def render(meshes, rgb, yaw, resolution, **kwargs):
        assert kwargs["samples"] == 2 and kwargs["portrait"]
        assert len(meshes) == 3
        return Image.new("RGB", resolution)
    monkeypatch.setattr(path_tracer, "render_path_traced", render)
    pkg = tmp_path / "simulation"
    manifest = create_asset("Fictional hiker", pkg, quality=QualityProfile.DRAFT,
                            explicit_overrides={"face_resolution": 1024},
                            simulate=True, trace_samples=2)
    assert manifest.simulate and not manifest.quality_report.failed_gates
    check = validate_asset(pkg)
    assert not check.failed_gates
    peaks = check.metrics["surface_materials"]["secondary_motion_mm"]
    assert len(peaks) == 6 and min(peaks.values()) > .1
    rig = json.loads((pkg/"rig.json").read_text())
    assert sum(map(len, rig["flat_panels_m"].values())) == 11
    doc, buf = _read_glb(pkg/"model.glb")
    from img_sculptor.pipeline.glb_skinner import _read_accessor
    from img_sculptor.pipeline.motion import check_clip
    surface = next(mesh for mesh in doc["meshes"] if "weights" in mesh)
    assert surface["extras"]["targetNames"][-1] == "inhale"
    assert 2 < rig["dynamics"]["inhale_mm"] < 5
    assert sum(row["stitches"] for row in rig["dynamics"]["garments"].values()) == 231
    clip = doc["animations"][-1]
    weights = next(ch for ch in clip["channels"] if ch["target"]["path"] == "weights")
    sampler = clip["samplers"][weights["sampler"]]
    control = _read_accessor(doc, buf, sampler["output"]).reshape(109, 41)
    np.testing.assert_allclose(control[[0, 54, 108], -1], [0., 1., 0.])
    np.testing.assert_array_equal(control[:36, 4:40], control[36:72, 4:40])
    target = surface["primitives"][0]["targets"][-1]["POSITION"]
    acc = doc["accessors"][target]
    off = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
    damaged = bytearray(buf)
    damaged[off:off+acc["count"]*12] = bytes(acc["count"]*12)
    with pytest.raises(ValueError, match="Static breathing"):
        check_clip(doc, damaged, surface, rig)
    doc["animations"].pop()
    _write_glb(pkg/"model.glb", doc, buf)
    (pkg/"renders"/"portrait_traced.png").unlink()
    failed = validate_asset(pkg).failed_gates
    assert {"L2_embedded_surface_materials", "L2_multiview_renders_present"} <= set(failed)


@pytest.mark.parametrize('options', [dict(trace_samples=-1), dict(trace_samples=33),
                                    dict(simulate=True, mode="mannequin")])
def test_bad_options_do_not_publish(tmp_path, options):
    dest = tmp_path / 'bad'
    with pytest.raises(ValueError):
        create_asset("test", dest, **options)
    assert not dest.exists()


@pytest.mark.parametrize("region,chain", [
    ("leg_L", ("hip_L", "knee_L", "ankle_L")),
    ("arm_R", ("shoulder_R", "elbow_R", "wrist_R")),
])
def test_hinge_skinning_blends_both_sides_of_joint(region, chain):
    from img_sculptor.pipeline.glb_skinner import _compute_region_skin_weights
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome()))["bones"]
    indices = [next(i for i,b in enumerate(bones) if b["name"] == k) for k in chain]
    a, b, c = [np.array(bones[i]["position"]) for i in indices]
    sample = b+np.linspace(-.18, .18, 25)[:, None]*(c-a)
    joints, weights = _compute_region_skin_weights(sample, bones, [[len(sample), region]])
    influence = (weights*(joints == indices[1])).sum(axis=1)
    assert influence[0] == 0 and influence[-1] == 1
    assert influence[12] == pytest.approx(.5)
    assert np.all(np.diff(influence) >= 0) and np.max(np.diff(influence)) < .10


@pytest.mark.parametrize("height", [155, 176, 193])
def test_roll_preserves_stance_and_transfers_weight(height):
    bones = build_rig_metadata(compute_landmarks(AnatomyGenome(height_cm=height)))['bones']
    indices = {b['name']: i for i, b in enumerate(bones)}
    points = []
    for side in ('L', 'R'):
        x, _, z = bones[indices['ankle_'+side]]['position']
        points.extend([[x, 0, z-.055], [x, 0, z+.14]])
    soles = np.array(points)
    tracks = stride(bones, soles)
    transforms = joint_transforms(bones, tracks)
    sway = tracks['root', 'translation'][:, 0]
    assert sway[18] > .018 and sway[54] < -.018
    support = []
    for i, side in enumerate(('L', 'R')):
        mats = transforms[:, indices['ankle_'+side]]
        foot = np.einsum("tij,kj->tki", mats[:, :3, :3], soles[2*i:2*i+2])+mats[:, None, :3, 3]
        foot = np.roll(foot, i*PERIOD//2, axis=0)
        np.testing.assert_allclose(foot[:, :, 0], soles[2*i, 0], atol=1e-6)
        assert foot[0, 1, 1] > .02 and foot[40, 0, 1] > .03
        np.testing.assert_allclose(foot[:41, :, 1].min(axis=1), 0, atol=1e-6)
        assert foot[56, :, 1].min() > .025
        # A contacting tread must move at a constant speed along the belt.
        for z in (foot[:9, 0, 2], foot[27:41, 1, 2]):
            np.testing.assert_allclose(np.diff(z, n=2), 0, atol=1e-6)
        support.append(np.roll(foot[:, :, 1].min(axis=1), i*PERIOD//2))
    np.testing.assert_allclose(np.minimum(*support), 0, atol=1e-6)


def test_sewing_uses_independent_piece_boundaries_and_fabric_response():
    from img_sculptor.anatomy.panel_dynamics import SHELL, TROUSERS
    rest = _cylinder()
    targets = np.repeat(rest[None], 16, axis=0)
    targets[5:, :, :, 0] += .006
    pins = np.zeros(rest.shape[:2], bool)
    pins[-1] = True
    results = []
    for name, fabric in (("sleeve_L", SHELL), ("leg_L", TROUSERS)):
        panels, springs, stitch = cut_panels(rest, name, separate=True)
        assert stitch.shape == (2*len(rest), 2)
        assert np.all(stitch[:, 1] >= pins.size)
        assert not set(stitch[:, 0]) & set(stitch[:, 1])
        assert set(stitch.ravel()) <= set(np.r_[springs[0], springs[1]])
        report = {}
        sewn = simulate_panel(rest, targets, pins, springs, 1/60, inset=.004, travel=.012,
                              seams=stitch, fabric=fabric, report=report)
        assert report['stitches'] == len(stitch)
        assert report['final_seam_gap_mm'] < 1e-8
        assert report['fabric']['name'] == fabric.name
        np.testing.assert_allclose(sewn[:, pins], targets[:, pins])
        results.append(sewn)
    assert np.max(np.abs(results[0]-results[1])) > .0002


def test_fold_repulsion_excludes_neighbours_and_respects_pins():
    from img_sculptor.anatomy.panel_dynamics import separate_folds
    reference = _cylinder().reshape(-1, 3)
    points = reference.copy()
    free = np.ones(len(points))
    free[0] = 0
    points[48] = points[0]
    # Adjacent across a periodic seam. These should not repel one another.
    points[31] = points[16]
    assert separate_folds(points, free, 16, .003, reference) == 1
    np.testing.assert_array_equal(points[0], reference[0])
    np.testing.assert_array_equal(points[31], points[16])
    assert np.linalg.norm(points[0]-points[48]) == pytest.approx(.003)


def test_cloth_responds_to_muscle_proxy():
    from img_sculptor.anatomy.panel_dynamics import drape_motion
    grid = _cylinder()
    def blend(ids):
        return np.broadcast_to(np.eye(4), (24, *ids.shape, 4, 4))
    args = (grid.reshape(-1,3), ("leg_L", 0, *grid.shape[:2]), blend, 1/60)
    plain = drape_motion(*args)[1]
    pressure = (np.linspace(0, 1, 24), np.zeros(24))
    flexed = drape_motion(*args, activation=pressure)[1]
    np.testing.assert_allclose(plain[0], flexed[0])
    assert np.linalg.norm((plain-flexed)[-1], axis=1).max() > .0005


def test_tissue_lag_body_fat_and_inertia():
    from img_sculptor.anatomy.panel_dynamics import tissue_response

    rest = _cylinder()
    targets = np.repeat(rest[None], 48, axis=0)
    linear = np.broadcast_to(np.eye(3), targets.shape[:-1]+(3, 3))
    drive = np.zeros_like(targets)
    drive[6:16, :, :, 2] = .003
    report = {}
    def run(fat):
        return tissue_response(rest, targets, linear, drive, fat, 1/60, report=report)
    lean, thicker = run(.05), run(.45)
    assert not lean[:6].any() and not thicker[:6].any()
    assert 0 < thicker[6, 0, 0, 2] < lean[6, 0, 0, 2] < .003
    assert lean[16, 0, 0, 2] > 0 and abs(lean[-1, 0, 0, 2]) < 1e-5
    assert report["tissue"]["body_fat_prior"] == .45
    drive.fill(0)
    assert not run(.2).any()
    targets[5:, :, :, 2] += .01
    assert run(.2)[5, 0, 0, 2] < 0
    with pytest.raises(ValueError):
        run(.5)

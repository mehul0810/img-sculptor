"""The parted scalp stays on the head and preserves independent tail data."""
import numpy as np

from img_sculptor.anatomy import head


def test_part_is_off_center_and_the_scalp_stays_over_its_support():
    steps = 96
    cap, flow, rays = head._scalp(steps)
    equations = head._template()['scalp'].astype(float)
    normal = equations[:,:3]
    center = np.array([0.,7.43,.55])
    # Every scalp point is outside the convex support surface, including the
    # part. This does not establish clearance against the complete head mesh.
    signed = np.max(cap.reshape(-1,3)@normal.T+equations[:,3], axis=1)
    assert signed.min() > 0.
    sample = len(cap)//3
    angles = np.linspace(-np.pi,np.pi,steps,endpoint=False)
    inverse = normal/(-equations[:,3:]-normal@center[:,None])
    hull = 1/(rays[sample]@inverse.T).max(1)
    rise = np.linalg.norm(cap[sample]-center,axis=1)-hull
    part = np.argmin(abs(angles-.18))
    neighbors = [np.argmin(abs(angles-a)) for a in (0.,.40)]
    assert rise[part] < min(rise[neighbors])-.012
    assert np.isfinite(flow).all()


def test_part_has_fewer_scalp_roots_without_changing_tail_on_cap_motion(monkeypatch):
    steps = 96
    first = head._groom(steps,lambda p:p,1.)[-1][1]
    n = steps*12
    roots = first.vertices[:n*48].reshape(n,12,4,3).mean(axis=2)[:,0]
    angle = np.arctan2(roots[:,0],roots[:,2]-.55)
    part = np.count_nonzero(abs(angle-.18)<.025)
    nearby = [np.count_nonzero(abs(angle-a)<.025) for a in (.08,.30)]
    assert part < min(nearby)
    cap,flow,rays=head._scalp(steps)
    monkeypatch.setattr(head, '_scalp', lambda _: (cap+np.array([.01,0.,0.]),flow,rays))
    moved = head._groom(steps,lambda p:p,1.)[-1][1]
    start,end=first.metadata['tail_vertex_range']
    assert moved.metadata['tail_vertex_range']==[start,end]
    np.testing.assert_array_equal(first.vertices[start:end],moved.vertices[start:end])
    assert len(first.vertices) == len(moved.vertices)

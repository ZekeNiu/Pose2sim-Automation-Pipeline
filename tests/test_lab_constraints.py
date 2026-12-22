"""MotionLab surface mechanics, registration, and frame isolation."""
from threading import Event
from types import SimpleNamespace as Item

import numpy as np
import pytest
from scipy.sparse import eye, csr_matrix

from pose2sim_pipeline_gui import lab_atlas, lab_deform as deform, lab_kernel
from pose2sim_pipeline_gui.lab_constraints import Fibres, Volumes, _volume, contact_pairs, separate
from pose2sim_pipeline_gui.lab_envelope import Envelope, _closed
from pose2sim_pipeline_gui.lab_route_guides import resample
from pose2sim_pipeline_gui.lab_tissue import _embedding, Footprints


def test_dynamic_arc_stations_and_duplicate_tangents():
    xyz = np.array([[0,0,0], [0,0,0], [0,2,0], [0,2,0], [0,0,0], [0,1,0], [1,1,0]], float)
    xyz.flags.writeable = False
    got = resample(xyz, np.array([[0,4],[4,7]]), 3)
    np.testing.assert_allclose(got[0], [[0,0,0],[0,1,0],[0,2,0]])
    np.testing.assert_allclose(got[1], xyz[4:])
    assert resample(xyz, np.array([[0,2]])) is None
    assert resample(xyz, np.array([[0,4],[5,7]])) is None


@pytest.mark.parametrize("level", [.55, 1., 1.5])
def test_material_cells_dont_cross_or_pull_the_anchor(level):
    a = np.linspace(0, .064, 65)
    p = np.column_stack((a,a*0,a*0)).astype("f4")*level
    p = np.vstack((p,p))
    anchors = np.zeros(len(p), bool)
    anchors[0] = True
    members = np.repeat([0,1],65)
    c = np.r_[np.arange(0,65,8), np.arange(65,130,8)]
    m = _embedding(p,members,p[c],members[c],anchors,level)
    values = m @ np.where(members[c]==0, 1., -2.)
    assert values[0] == 0.
    assert np.all(values[:65] >= 0.)
    assert max(np.diff(values[:65])) < .06
    np.testing.assert_allclose(values[65:], -2., atol=5.e-7)


def test_forearm_crossing_tendon_and_intrinsic_hand_are_distinct():
    assert "radius_l" in lab_atlas._candidates("Extensor pollicis brevis", "上肢", "l")
    assert lab_atlas._candidates("Flexor pollicis brevis", "上肢", "l") == {"hand_l"}
    assert lab_atlas._candidates("Lateral rectus muscle", "头颈", "") == {"head"}
    assert lab_atlas._candidates("Sternocleidomastoid muscle", "头颈", "") == {"head","torso"}


def test_xpbd_tendon_resists_tension_but_can_go_slack():
    positions = np.array([[0,0,0],[1.25,0,0],[1.25,0,0],[.95,0,0]], "f4")
    graph = Item(location=positions, movable=np.array([0,1,1,1],"f4"),
                 links=np.array([[0,1],[0,2],[0,3]]),
                 material=np.array([[1,.012,1],[1,.7,0],[1,.012,1]],"f4"))
    solver = Fibres.prepare(graph)
    lam = np.zeros(3,"f4")
    for _ in range(6):
        solver.project(positions,lam)
    assert 1 < positions[1,0] < positions[2,0] < 1.25
    assert positions[3,0] == pytest.approx(.95)
    np.testing.assert_array_equal(positions[0],0.)
    assert lam[0] < 0 and lam[2] == 0


def test_volume_corrects_interior_without_moving_origin():
    x = np.array([[0,0,0],[.02,0,0],[0,.02,0],[0,0,.04]],"f4")
    graph = Item(location=x, movable=np.array([0,1,1,1],"f4"), volumes=np.array([[0,1,2,3]]))
    v = Volumes.prepare(graph)
    p = x.copy()
    p[-1] *= .55
    lam = np.zeros(1,"f4")
    for _ in range(5):
        v.project(p,lam)
    ratio = _volume(p,graph.volumes)[0]/v.rest
    assert .85 < ratio[0] <= 1.01
    np.testing.assert_array_equal(p[0],x[0])


def test_contact_in_a_new_pose_allows_sliding_and_excludes_derived_surface():
    x = np.array([[0,0,0],[.05,0,0],[.1,0,0]],"f4")
    graph = Item(location=x, movable=np.array([0,1,1],"f4"), owner=np.arange(3),
                 scale=1., contact=np.array([True,True,False]))
    p = x*.02
    original = p.copy()
    separate(graph,p,contact_pairs(graph,p))
    assert original[1,0] < p[1,0] <= .006
    np.testing.assert_array_equal(p[[0,2]],original[[0,2]])
    np.testing.assert_array_equal(p[:,1:],0.)
    p=x.copy()
    separate(graph,p,contact_pairs(graph,p))
    np.testing.assert_array_equal(p,x)


def test_closed_surface_and_world_motion_invariance():
    f = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],np.int32)
    assert _closed(f,4)
    assert not _closed(f[1:],4)
    assert not _closed(np.vstack((f[0,::-1],f[1:])),4)
    x = np.array([[0,0,0],[.02,0,0],[0,.02,0],[0,0,.04]],"f4")
    owner = np.zeros(4,int)
    skin = Item(neutral=x, faces=f, owners=owner)
    env = Envelope.prepare(skin, {0:Item(family="bundle",vertices=slice(0,4),key="bundle")},
                           Item(spread=eye(4,dtype="f4"),scale=1.), owner.astype(bool))
    assert len(env.parts) == 1
    p=x.copy()
    p[-1]*=.6
    moved=p.copy()+np.array([1.2,-1.,.1],"f4")
    env.apply(p)
    env.apply(moved)
    np.testing.assert_allclose(moved-p, np.broadcast_to([1.2,-1.,.1],p.shape),atol=1.e-6)
    assert np.isfinite(p).all()


@pytest.mark.parametrize("scale", [.55, 1., 1.5])
def test_short_edge_stays_continuous_at_activation_and_follows_new_neighbour(scale):
    # The long edge pulls vertex 1 towards its fixed root. Edge 1-2 starts
    # either side of its upper bound. The slack case must also move vertex 2
    # during this pass, without waiting for a second pressure projection.
    env = Envelope(np.array([[0, 1], [1, 2]], "i4"),
                   np.array([[.0048, .0172], [.00048, .00172]], "f4")*scale,
                   np.array([0., 1., 1.], "f4"), np.empty((0, 4), "i4"),
                   np.empty(0), np.empty((0, 3), "i4"), scale)
    results = []
    for offset in (-1.e-7, 1.e-7):
        p = np.zeros((3, 3), "f4")
        p[:, 0] = np.array([0., .023, .02472+offset])*scale
        start = p.copy()
        env._limit(p)
        np.testing.assert_array_equal(p[0], start[0])
        assert p[1, 0] < start[1, 0] and p[2, 0] < start[2, 0]
        assert .001*scale < p[2, 0]-p[1, 0] < .0023*scale
        results.append(p.copy())
        env._limit(p)
        env.apply(start)
        np.testing.assert_allclose(start, p, atol=1.e-7*scale)
    np.testing.assert_allclose(results[0], results[1], atol=2.e-7*scale)


def test_collapsing_edge_does_not_reverse_a_full_pressure_correction():
    env = Envelope(np.array([[0, 1]], "i4"), np.array([[.0048, .0172]], "f4"),
                   np.ones(2, "f4"), np.empty((0, 4), "i4"), np.empty(0),
                   np.empty((0, 3), "i4"), 1.)
    poses = []
    for sign in (-1., 1.):
        p = np.zeros((2, 3), "f4")
        p[1, 0] = sign*1.e-8
        env.apply(p)
        assert 1.e-8 < sign*(p[1, 0]-p[0, 0]) < .0001
        poses.append(p)
    np.testing.assert_allclose(poses[0], poses[1], atol=.0001)


def test_attachment_is_material_and_follows_the_parent():
    pin = Footprints(np.array([0]),np.array([0]),np.array([[.2,0,0,1]],"f4"),
                     np.array([0,1]),csr_matrix([[1.],[.25]]))
    x = np.zeros((3,3),"f4")
    pose = np.eye(3,4)[None]
    pose[0,:,3] = [.1,1.,.5]
    pin.apply(pose,x)
    np.testing.assert_allclose(x[0],[.3,1.,.5])
    np.testing.assert_allclose(x[1],x[0]*.25)
    np.testing.assert_array_equal(x[2],0.)


def test_precompute_is_cancel_safe_and_rejects_non_finite_data(monkeypatch):
    shape = (3,2,3)
    value = np.zeros(shape,"i2")
    assert deform.valid({"delta":value},shape,1.)
    assert not deform.valid({"delta":value[:2]},shape,1.)
    assert not deform.valid({"delta":value.astype("f4")},shape,1.)
    value[0,0,0]=-32768
    assert not deform.valid({"delta":value},shape,1.)
    with pytest.raises(ValueError):
        deform.encode(np.array([np.nan]))
    class Fake:
        def read(self):
            return None
        def write(self, _):
            pytest.fail("partial result published")
    monkeypatch.setattr(deform,"_cache",lambda *a:Fake())
    stop=Event()
    def predict(i):
        if i==1:
            stop.set()
        return np.zeros((2,3),"f4"),None
    dummy=Item(graph=Item(location=value[0],scale=1.), moves=np.arange(3), projector=object(),
               _frame=lambda i,p:deform.encode(p),frames=None)
    deform.Deformation.precompute(dummy,Item(predict=predict),None,None,stop)
    assert dummy.frames is None


@pytest.mark.parametrize("count", [2, 3])
def test_cached_prefix_prepares_uncovered_frames_before_seeking(monkeypatch, count):
    cached = np.zeros((2, 4, 3), "i2")
    monkeypatch.setattr(deform, "_MAX_BYTES", cached.nbytes)
    monkeypatch.setattr(deform, "_cache", lambda *args: Item(read=lambda: {"delta": cached}))
    solver = object()
    monkeypatch.setattr(deform.Projector, "prepare", lambda *args: solver)
    state = Item(graph=Item(location=cached[0], scale=1.), moves=np.arange(count),
                 projector=None, tissues={}, frames=None, reused=False)
    deform.Deformation.precompute(state, Item(), None, None, Event())
    assert state.reused and state.frames is cached
    assert state.projector is (solver if count > len(cached) else None)


def test_invalid_shapes_stay_out_of_optional_native_kernel():
    p = np.zeros((4,3),"f4")
    assert lab_kernel.pose(np.zeros((3,8),"f4"),p,p) is None
    assert not lab_kernel.surface(p,p,np.zeros((3,1),"i4"))


def test_last_frame_is_not_the_end_of_a_partial_cache():
    seen = []
    state = Item(moves=np.arange(3), frames=np.zeros((2, 1, 3), "i2"), projector=object(),
                 graph=Item(spread=None), normals=Item(reconstruct=lambda *args: None),
                 _frame=lambda i, p: seen.append(i) or np.zeros((1, 3), "i2"))
    deform.Deformation.apply(state, None, -1, None, None, True)
    assert seen == [2]

"""The live anatomical overlay is an optional whole pose, never a source of measurements."""
from io import BytesIO
from itertools import product

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_shoulder, realtime_muscle as layer
from pose2sim_pipeline_gui.realtime_rig import DisplayRig
from test_lab_shoulder import _trial
from test_realtime_models import sample


class FakeWorker:
    geometry = object()
    value = None

    def take(self):
        value, self.value = self.value, None
        return value


def test_shoulder_cache_is_neutral_geometry_only(monkeypatch):
    t = _trial([0., 45., 134.])
    t["rig_ribs"] = np.asarray(list(product((-.14, -.1), (1.12, 1.2), (-.04, .04))))
    cache, calls = {}, []
    actual = lab_shoulder._rib_clearance

    def count(*args):
        calls.append(args[1])
        return actual(*args)

    monkeypatch.setattr(lab_shoulder, "_rib_clearance", count)
    a, checks = lab_shoulder.shoulder_motion(t, clearance_cache=cache)
    assert len(calls) == 2 and all(v["usable"] for v in checks.values())
    t["rig_moves"] = _trial([0., 90., 147.])["rig_moves"]
    b, q = lab_shoulder.shoulder_motion(t, clearance_cache=cache)
    assert len(calls) == 2
    assert not np.array_equal(a["scapula_l"], b["scapula_l"])
    ref, quality = lab_shoulder.shoulder_motion(t)
    assert q == quality and len(calls) == 4
    for k, v in ref.items():
        np.testing.assert_array_equal(v, b[k])
    t["rig_ribs"][0,0] += .002
    lab_shoulder.shoulder_motion(t, clearance_cache=cache)
    assert len(calls) == 6 and len(cache) == 2
    t["rig_moves"][1, 1, 0, 3] += .02
    _, quality = lab_shoulder.shoulder_motion(t, clearance_cache=cache)
    assert not quality["r"]["usable"]


def test_worker_only_keeps_latest_frame_and_never_sends_room_or_camera_data():
    rig = DisplayRig()
    a = rig.solve(sample())
    moved = sample(.04)
    for v in moved["points3d"].values():
        v[0] += 12.
        v[2] -= 8.
    b = rig.solve(moved)
    payload = layer.request(b)
    assert payload.keys() == {"axes", "root"} and len(payload["axes"]) == 15
    np.testing.assert_allclose(payload["root"], layer.request(a)["root"], atol=2e-6)
    worker = layer.Worker()
    for i in range(36):
        worker.submit(layer.Ticket(1, i, .03*i, b, False))
    assert worker.pending.serial == 35
    worker.close()
    assert worker.pending is None and worker.stopped


def test_live_rejects_expired_and_reset_poses_does_not_flicker_or_starve():
    rig, stream, worker = DisplayRig(), layer.Queue(), FakeWorker()
    tickets, shown = [], []
    for i in range(50):
        p = rig.solve(sample(i/30))
        tickets.append(stream.observe(p, i/30))
        if i >= 5 and i % 3 == 0:
            worker.value = tickets[i-3], {"frame":i-3}
        pair = stream.poll(worker, i/30)
        if pair:
            assert pair[0].pose is tickets[pair[2]["frame"]].pose
            shown.append(i)
    assert shown == list(range(9, 50))
    old = tickets[-1]
    gap = sample(50/30)
    del gap["points3d"]["RElbow"]
    assert stream.observe(rig.solve(gap), 50/30) is None
    worker.value = old, {"frame":49}
    assert stream.poll(worker, 51/30) is None
    for i in range(51, 80):
        ticket = stream.observe(rig.solve(sample(i/30)), i/30)
        if ticket:
            worker.value = ticket, {"value":i}
            assert stream.poll(worker, i/30+.30) is None
    assert stream.slow
    stream.observe(DisplayRig().solve(sample()), 81/30)
    worker.value = ticket, {"value":79}
    assert stream.poll(worker, 81/30) is None


def test_paused_replay_accepts_only_current_selection_even_after_slow_load():
    queue, worker = layer.Queue(replay=True), FakeWorker()
    rig = DisplayRig()
    older = queue.observe(rig.solve(sample()), 0)
    current = queue.observe(rig.solve(sample(.03)), .03, jumped=True)
    worker.value = older, {"old":1}
    assert queue.poll(worker, .04) is None
    worker.value = current, {"new":1}
    assert queue.poll(worker, 4.)[0] is current
    queue.observe(None, 4.05)
    assert queue.poll(worker, 4.08) is None


def test_arrays_are_bounded_before_any_native_render():
    data = dict(vertices=np.zeros((1,3,3),"f4"), normals=np.zeros((1,3,3),"f4"),
                runs=np.array([[0,0,3]],"i4"), material=np.zeros((3,4),"f4"),
                bellies=np.array([[0,1,2]],"i4"), tendons=np.array([[0,2,1]],"i4"))
    stream = BytesIO()
    layer.send(stream, data)
    stream.seek(0)
    restored = layer.receive(stream)
    layer._validate_mesh(restored)
    for key, value in restored.items():
        np.testing.assert_array_equal(value, data[key])
    data["tendons"][0,-1] = 3
    with pytest.raises(ValueError):
        layer._validate_mesh(data)
    with pytest.raises(ValueError):
        layer._validate_frame(restored, dict(poses=np.zeros((1,3,4),"f4"),
                              points=np.zeros((2,3),"f4"), directions=np.zeros((3,3),"f4")))

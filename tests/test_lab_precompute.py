"""Independent frames must give the same result in any scheduling order."""
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix

from pose2sim_pipeline_gui import lab_deform as deform, lab_kernel
from pose2sim_pipeline_gui.lab_tissue import _grid, model_scale


def test_local_changes_do_not_move_unrelated_control_cell_boundaries():
    ref = np.array([[[-.15, 0., -.2], [.24, 1.65, .2]]])
    x = np.array([[0., -.01, 0.], [0., .231, .02], [0., .244, .02], [0., .256, .02]])
    skin = SimpleNamespace(tracks={"rig_bounds": ref}, neutral=x)
    scale = model_scale(skin)
    first = _grid(skin, scale)
    x[0] = [-.17, -.046, -.02]
    next_grid = _grid(skin, model_scale(skin))
    assert model_scale(skin) == scale == 1.
    assert np.all(next_grid >= 0)
    np.testing.assert_array_equal(first[1:]-first[1], next_grid[1:]-next_grid[1])
    assert np.array_equal(first[1], first[2]) and not np.array_equal(first[2], first[3])
    skin.tracks.clear()
    assert model_scale(skin) > 0 and _grid(skin, model_scale(skin)).shape == x.shape


@pytest.mark.parametrize("outcome", ["ok", "stop", "error"])
def test_workers_publish_in_frame_order_or_not_at_all(monkeypatch, outcome):
    published, calls = [], []
    lock, both, stop = Lock(), Barrier(2, timeout=5), Event()
    entry = SimpleNamespace(read=lambda: None, write=published.append)
    monkeypatch.setattr(deform, "_cache", lambda *args: entry)
    monkeypatch.setattr(deform, "_worker_count", lambda n: 2)
    state = SimpleNamespace(graph=SimpleNamespace(location=np.zeros((3, 3)), scale=1.),
                            moves=np.arange(32), projector=object(), frames=None,
                            _frame=lambda i, p: np.full((3, 3), p, "i2"))

    def predict(i):
        with lock:
            calls.append(i)
            number = len(calls)
        if number <= 2:
            both.wait()
        if number == 1:
            if outcome == "error":
                raise ValueError("worker failed")
            if outcome == "stop":
                stop.set()
        return i + 10, None

    args = state, SimpleNamespace(predict=predict), None, None, stop
    if outcome == "error":
        with pytest.raises(ValueError, match="worker failed"):
            deform.Deformation.precompute(*args)
    else:
        deform.Deformation.precompute(*args)
    if outcome == "ok":
        assert sorted(calls) == list(range(32)) and len(published) == 1
        assert published[0]["delta"] is state.frames and state.projector is None
        np.testing.assert_array_equal(state.frames[:, 0, 0], np.arange(32) + 10)
    else:
        assert not published and state.frames is None and state.projector is not None


@pytest.mark.parametrize("width", [3, 8])
def test_sparse_blends_preserve_order_and_empty_rows(width, monkeypatch):
    rng = np.random.default_rng(376)
    w = rng.normal(size=(129, 27)).astype("f4")
    w[w < 1] = 0
    w[0] = 0
    op = csr_matrix(w)
    values = rng.normal(size=(w.shape[1], width)).astype("f4")
    expected = op @ values
    for _ in range(2):
        assert lab_kernel.blend(op, values).tobytes() == expected.tobytes()
        np.testing.assert_array_equal(lab_kernel.blend(op, values[:, ::-1]), op @ values[:, ::-1])
        monkeypatch.setattr(lab_kernel, "_library", None)


def test_trilinear_matches_reference_at_boundary_and_outside(monkeypatch):
    rng = np.random.default_rng(109)
    field = rng.normal(size=(3, 27, 16, 9)).astype("f4")
    coords = rng.uniform(-1, [27, 16, 9], (6000, 3)).astype("f4")
    coords[:5] = [[0, 0, 0], [26, 15, 8], [26, 0, 7.25], [26.01, 0, 0], [0, -1e-8, 0]]
    expected = np.column_stack([map_coordinates(axis, coords.T, order=1) for axis in field])
    for _ in range(2):
        assert lab_kernel.interpolate(field, coords).tobytes() == expected.tobytes()
        monkeypatch.setattr(lab_kernel, "_library", None)

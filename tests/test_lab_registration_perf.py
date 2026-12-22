"""Check the registration math independently of worker scheduling."""

from threading import Event

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pose2sim_pipeline_gui import lab_atlas, lab_tissue


@pytest.mark.parametrize("cpus, rows, workers", [(None, 100000, 1), (2, 100000, 1),
                                               (6, 100000, 3), (48, 100000, 4), (48, 120, 1)])
def test_limit_registration_threads(monkeypatch, cpus, rows, workers):
    monkeypatch.setattr(lab_tissue.os, "cpu_count", lambda: cpus)
    assert lab_tissue.query_workers(rows) == workers


def test_registration_queries_are_byte_identical(monkeypatch):
    rng = np.random.default_rng(743)
    x = rng.normal(size=(33000, 3)).astype("f4")
    bones = ["a", "b", "c", "d"]
    allowed = rng.random((len(x), len(bones))) > .35
    allowed[:, 0] = True
    allowed[:, -1] = False
    trees = {key: cKDTree(x[i::80]) for i, key in enumerate(bones)}
    groups = np.arange(len(x)) % 5
    control = np.arange(0, len(x), 27)
    fixed = np.arange(len(x)) % 81 == 0

    def solve(cpus):
        monkeypatch.setattr(lab_tissue.os, "cpu_count", lambda: cpus)
        w = lab_atlas._weights(x, allowed, trees, bones, Event())
        m = lab_tissue._embedding(x, groups, x[control], groups[control], fixed, 1.)
        return w, m.data, m.indices, m.indptr

    for single, parallel in zip(solve(1), solve(12)):
        assert single.dtype == parallel.dtype and single.shape == parallel.shape
        assert single.tobytes() == parallel.tobytes()


@pytest.mark.parametrize("cpus", [1, 16])
def test_cancel_or_failure_during_distance_queries(monkeypatch, cpus):
    monkeypatch.setattr(lab_tissue.os, "cpu_count", lambda: cpus)
    stop = Event()
    x = np.zeros((33000, 3))
    allowed = np.ones((len(x), 2), bool)

    class Tree:
        def query(self, points, eps):
            if fail:
                raise ValueError("broken query")
            stop.set()
            return np.zeros(len(points)), None

    trees = {"a": Tree(), "b": Tree()}
    fail = False
    assert lab_atlas._weights(x, allowed, trees, list(trees), stop) is None
    stop.clear()
    fail = True
    with pytest.raises(ValueError, match="broken query"):
        lab_atlas._weights(x, allowed, trees, list(trees), stop)

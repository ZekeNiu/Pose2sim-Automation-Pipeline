"""The optional replay cache must never substitute another model or motion."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_anatomy, lab_anatomy_cache as cache, lab_replay as replay, paths


def test_control_cache_replaces_old_trial_but_preserves_unrelated_file(tmp_path):
    entries = [cache.Cache(tmp_path, cache.CONTROL_MAGIC + bytes([i])*32) for i in range(4)]
    for i, entry in enumerate(entries[:3]):
        entry.write({"delta": np.full((2, 3, 3), i, "i2")})
        assert (entry.read()["delta"] == i).all()
    assert sum(entry.read() is not None for entry in entries) == 2
    unrelated = entries[0].slots[0]
    unrelated.write_bytes(b"unrelated")
    entries[3].write({"delta": np.zeros((1, 1, 3), "i2")})
    assert entries[3].read() is not None
    assert unrelated.read_bytes() == b"unrelated"


@pytest.fixture
def trial(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "test.mot"
    path.write_text("movement")
    model = path.with_suffix(".osim")
    model.write_text("<Body><mesh_file>femur.vtp</mesh_file></Body>")
    home = tmp_path / "installed"
    lib = home / "runtime/Lib"
    geometry = lib / "site-packages/Pose2Sim/OpenSim_Setup/Geometry"
    geometry.mkdir(parents=True)
    (lib / "opensim").mkdir()
    for file in (home / "MotionLab.exe", lib / "opensim/version.py", lib / "opensim/osimSimulation.dll",
                 geometry / "ulna_rv.vtp", geometry / "ulna_lv.vtp", geometry / "femur.vtp"):
        file.write_bytes(b"original")
    python = home / "runtime/python.exe"
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", workspace)
    monkeypatch.setattr(paths, "SPORTS3D_PYTHON", python)
    monkeypatch.setattr(cache, "sys", SimpleNamespace(platform="win32", executable=str(python)))
    monkeypatch.setenv("POSE2SIM_INSTALL_ROOT", str(home))
    source = replay.model_identity(path)
    t = np.array([0., .03])
    data = dict(
        times=t, anatomy_source=np.array(["test", *source]), anatomy_version=np.asarray(lab_anatomy._VERSION),
        anatomy_keys=np.array(["glmed1_r"]), anatomy_length_mm=np.array([[100., np.nan]]),
        anatomy_wrap_disagreement_m=np.zeros(1), anatomy_neutral_length_mm=np.ones(1),
        anatomy_points=np.zeros((4, 3)), anatomy_bounds=np.array([[[0, 2], [2, 4]]]),
        anatomy_neutral_points=np.zeros((2, 3)), anatomy_neutral_bounds=np.array([[0, 2]]),
        rig_names=np.array(["pelvis"]), rig_bounds=np.zeros((1, 2, 3)), rig_moves=np.zeros((2, 1, 3, 4)),
        rig_neutral=np.zeros((1, 3, 4)), rig_condyles=np.ones((2, 2)), rig_chest=np.empty((0, 3)),
        rig_ribs=np.empty((0, 3)), bone_joint_names=np.array(["Hip"]), bone_joint_centers=np.zeros((1, 3)),
    )
    calls = []
    def export(p, stop, *, anatomy):
        assert p == path and anatomy
        calls.append(p)
        return data
    monkeypatch.setattr(replay, "_export_model", export)
    item = cache.identify(path, model, source)
    assert item and cache.compatible(data, source, t)
    return SimpleNamespace(item=item, calls=calls, data=data, path=path, model=model, source=source,
                           geometry=geometry, home=home, run=lambda: replay.anatomy_tracks(path, Event(), source, t))


def test_cache_round_trip_rejects_changed_inputs_and_preserves_nan_bytes(trial):
    original = trial.run()
    again = trial.run()
    assert again is not original and len(trial.calls) == 1
    for key, value in original.items():
        assert (value.dtype, value.shape, value.tobytes()) == (
            again[key].dtype, again[key].shape, again[key].tobytes())
    assert not cache.compatible(again, ("other", "source"), again["times"])
    assert not cache.compatible(again, trial.source, again["times"] + .001)
    assert not cache.compatible(dict(again, anatomy_bounds=np.array([[[0, 2], [2, 5]]])),
                                trial.source, again["times"])
    trial.path.write_text("replaced")
    with pytest.raises(ValueError):
        trial.run()
    assert len(trial.calls) == 1


def test_runtime_and_same_size_geometry_overrides_invalidate_the_cache(trial):
    trial.run()
    mesh = trial.geometry / "femur.vtp"
    old = mesh.stat()
    mesh.write_bytes(b"modified")
    os.utime(mesh, ns=(old.st_atime_ns, old.st_mtime_ns))
    trial.run()
    (trial.model.parent / mesh.name).write_bytes(b"override")
    trial.run()
    (trial.home / "MotionLab.exe").write_bytes(b"upgrade")
    trial.run()
    assert len(trial.calls) == 4
    assert len(list(trial.item.folder.iterdir())) == 2


def test_changed_geometry_during_read_cannot_pair_with_a_loaded_pose(trial, monkeypatch):
    trial.run()
    read = cache.Cache.read
    def change(item):
        data = read(item)
        (trial.geometry / "femur.vtp").write_bytes(b"changed")
        return data
    monkeypatch.setattr(cache.Cache, "read", change)
    with pytest.raises(ValueError, match="几何文件"):
        trial.run()


def test_no_cache_on_unverified_runtime_or_outside_the_workspace(trial, monkeypatch):
    with monkeypatch.context() as scope:
        scope.delenv("POSE2SIM_INSTALL_ROOT")
        assert trial.run() is trial.data
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", trial.home)
    assert trial.run() is trial.data
    assert len(trial.calls) == 2
    assert not trial.item.folder.exists()


def test_recompute_malformed_data_and_preserve_unrelated_files(trial):
    trial.item.write(dict(trial.data, anatomy_neutral_bounds=np.array([[1, 2]])))
    first, unrelated = trial.item.slots
    unrelated.write_bytes(b"user file")
    assert trial.run() is trial.data
    assert trial.run() is not trial.data and len(trial.calls) == 1
    assert unrelated.read_bytes() == b"user file" and first.is_file()


def test_incomplete_or_invalid_geometry_forces_fresh_export(trial):
    for changes in (
        dict(anatomy_version=np.array([lab_anatomy._VERSION])),
        dict(bone_joint_names=np.array([["Hip"]])),
        dict(bone_joint_names=np.array(["Hip", "Hip"]), bone_joint_centers=np.zeros((2, 3))),
        dict(rig_moves=np.full_like(trial.data["rig_moves"], np.nan)),
        dict(rig_chest=np.full((1, 3), np.nan)),
        dict(anatomy_points=np.full_like(trial.data["anatomy_points"], np.inf)),
        dict(anatomy_keys=np.array(["ext_BRA_r"])),
    ):
        trial.item.write({**trial.data, **changes})
        assert trial.run() is trial.data
        assert trial.run() is not trial.data


def test_missing_and_partial_elbow_paths_preserve_reference_values(trial):
    from pose2sim_pipeline_gui.lab_extensions import ARM26_HASH, ULNA_HASH

    data = dict(trial.data, anatomy_neutral_length_mm=np.array([np.nan]))
    assert cache.compatible(data, trial.source, data["times"])
    data.update(anatomy_keys=np.array(["ext_BRA_r"]), anatomy_elbow_source=np.array([ARM26_HASH, ULNA_HASH]))
    assert cache.compatible(data, trial.source, data["times"])
    data["anatomy_elbow_source"] = np.array([ULNA_HASH, ARM26_HASH])
    assert not cache.compatible(data, trial.source, data["times"])


def test_concurrent_writers_ignore_stale_parts_and_only_clean_their_own(trial, monkeypatch):
    folder = trial.item.folder
    folder.mkdir(parents=True)
    stale = folder / "tracks.part"
    stale.write_bytes(b"unrelated")
    other = cache.Cache(folder, cache._MAGIC + b"x" * 32)
    barrier = Barrier(2, timeout=5)
    save = np.savez

    def simultaneous(*args, **kwargs):
        barrier.wait()
        save(*args, **kwargs)

    monkeypatch.setattr(np, "savez", simultaneous)
    with ThreadPoolExecutor(2) as pool:
        writes = [pool.submit(item.write, dict(trial.data, times=np.array([value])))
                  for value, item in enumerate((trial.item, other))]
        for job in writes:
            job.result()
    assert trial.item.read()["times"].tolist() == [0]
    assert other.read()["times"].tolist() == [1]
    assert stale.read_bytes() == b"unrelated"
    assert set(folder.iterdir()) == {stale, *trial.item.slots}


def test_corrupt_truncated_or_oversized_data_cannot_replace_an_export(trial, monkeypatch):
    trial.run()
    slot = trial.item.slots[0]
    file = slot.read_bytes()
    for damaged in (file[:-1], file[:-1] + bytes([file[-1] ^ 1]), b"invalid"):
        slot.write_bytes(damaged)
        assert trial.item.read() is None
    monkeypatch.setattr(cache, "_MAX", 32)
    slot.write_bytes(file)
    assert trial.item.read() is None
    assert trial.run() is trial.data and len(trial.calls) == 2
    assert slot.read_bytes() == file


def test_failed_replace_or_cancel_never_overwrites_a_valid_entry(trial, monkeypatch):
    trial.run()
    def fail(*args):
        raise PermissionError
    monkeypatch.setattr(cache.os, "replace", fail)
    trial.item.write(trial.data)
    assert trial.item.read() is not None
    assert len(list(trial.item.folder.iterdir())) == 1
    stop = Event()
    stop.set()
    assert replay.anatomy_tracks(trial.path, stop, trial.source, trial.data["times"]) is None
    assert len(trial.calls) == 1


def test_objects_and_compressed_members_are_rejected_before_numpy_load(monkeypatch):
    payloads = []
    for save, array in ((np.savez, np.array([None])), (np.savez_compressed, np.zeros(50))):
        buf = BytesIO()
        save(buf, array)
        payloads.append(buf.getvalue())
    monkeypatch.setattr(np, "load", lambda *_a, **_kw: pytest.fail("Unsafe cache read"))
    for raw in payloads:
        assert cache._unpack(raw) is None

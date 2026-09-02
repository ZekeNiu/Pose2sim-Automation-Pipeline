import json
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time

import numpy as np
import pytest

from pose2sim_pipeline_gui.forcepose_data import ForcePoseSettings, prepare_sequence
from pose2sim_pipeline_gui.forcepose_bridge import signature, list_forcepose_trials
from pose2sim_pipeline_gui.forcepose_report import generate_force_reports, write_force_sto
from pose2sim_pipeline_gui.forcepose_runtime import ForcePoseCancelled, ForcePoseProcess, import_model_package, MODEL_NAME


def test_sto_is_loadable_by_opensim_and_units_are_newtons(tmp_path):
    times = 2 + np.arange(100) / 50
    prepared = prepare_sequence(times, np.ones((100, 17, 2)), np.arange(100), 640, 480, ForcePoseSettings("cam01.mp4", 80))
    forces = np.tile([1., 5., -1., 2., 4., -2.], (100, 1))
    metadata = dict(prepared.metadata, settings={"camera": "cam01.mp4"}, time_basis="source_video_timestamps")
    generate_force_reports(tmp_path, prepared, forces, 80, metadata)
    sto = tmp_path / "forcepose_forces_001.sto"
    header = sto.read_text(encoding="utf-8").splitlines()
    stored = np.loadtxt(sto, skiprows=header.index("endheader") + 2)
    np.testing.assert_allclose(stored[:, 0], times)
    np.testing.assert_allclose(stored[:, 1:], forces * 80)
    assert (tmp_path / "受力估算.xlsx").is_file()
    script = "import opensim,sys; t=opensim.TimeSeriesTable(sys.argv[1]); print(t.getNumRows(),t.getNumColumns(),t.getIndependentColumn()[0])"
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "forcepose_forces_001.sto")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "100 6 2.0" in result.stdout


def test_gaps_export_separate_sto_files(tmp_path):
    times = np.r_[np.arange(100) / 50, 5 + np.arange(100) / 50]
    prepared = prepare_sequence(times, np.ones((200, 17, 2)), np.arange(200), 640, 480, ForcePoseSettings("cam01.mp4", 70))
    generate_force_reports(tmp_path, prepared, np.ones((200, 6)), 70, dict(prepared.metadata, time_basis="source_video_timestamps"))
    assert len(list(tmp_path.glob("*.sto"))) == 2
    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["segments"][1]["start"] == 5


def test_cache_signature_changes_with_input_or_settings(tmp_path):
    source = tmp_path / "pose.json"
    source.write_text("first")
    settings = ForcePoseSettings("cam01.mp4", 70)
    first = signature(settings, [source])
    source.write_text("second")
    assert first != signature(settings, [source])
    assert signature(settings, [source]) != signature(ForcePoseSettings("cam01.mp4", 71), [source])


def test_forcepose_workspace_never_becomes_a_batch_trial(tmp_path):
    for name in ["Trial1", "forcepose"]:
        folder = tmp_path / name / "videos"
        folder.mkdir(parents=True)
        (folder / "cam01.mp4").write_bytes(b"video")
    assert list_forcepose_trials(tmp_path) == [tmp_path / "Trial1"]


def test_model_archive_only_extracts_exact_file(tmp_path):
    archive = tmp_path / "models.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in [("coco_2d/" + MODEL_NAME, b"model"), ("../../escape.txt", b"escape")]:
            item = tarfile.TarInfo(name)
            item.size = len(content)
            tar.addfile(item, io.BytesIO(content))
    target = tmp_path / "safe" / MODEL_NAME
    record = import_model_package(archive, target)
    assert target.read_bytes() == b"model"
    assert len(record["sha256"]) == 64
    assert not (tmp_path / "escape.txt").exists()


def test_cancel_before_spawn_and_new_process_can_retry():
    process = ForcePoseProcess()
    process.cancel()
    with pytest.raises(ForcePoseCancelled):
        process.run([sys.executable, "-c", "print('should not run')"])
    logs = ForcePoseProcess().run([sys.executable, "-c", "print('重试成功')"])
    assert logs == ["重试成功"]


def test_cancel_active_subprocess():
    process = ForcePoseProcess()
    ready = threading.Event()
    errors = []
    def task():
        try:
            process.run([sys.executable, "-u", "-c", "import time; print('ready'); time.sleep(30)"], lambda line: ready.set())
        except ForcePoseCancelled:
            errors.append("cancelled")
    thread = threading.Thread(target=task)
    thread.start()
    assert ready.wait(10)
    process.cancel()
    thread.join(10)
    assert not thread.is_alive()
    assert errors == ["cancelled"]


def test_sto_rejects_nonfinite_and_unsorted_data(tmp_path):
    with pytest.raises(ValueError):
        write_force_sto(tmp_path / "bad.sto", np.array([1., 0.]), np.ones((2, 6)))
    with pytest.raises(ValueError):
        write_force_sto(tmp_path / "bad.sto", np.array([0., 1.]), np.full((2, 6), np.nan))

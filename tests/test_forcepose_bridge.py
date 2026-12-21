import json
from pathlib import Path

import numpy as np
import pytest

from pose2sim_pipeline_gui import forcepose_bridge as bridge
from pose2sim_pipeline_gui import forcepose_runtime as runtime
from pose2sim_pipeline_gui.forcepose_data import ForcePoseSettings, prepare_sequence
from pose2sim_pipeline_gui.forcepose_report import export_opensim_bundle, generate_force_reports


def result_fixture(tmp_path):
    trial = tmp_path / "trial"
    video = trial / "videos" / "cam01.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"test video identity, not media")
    pose = trial / "pose" / "cam01_json"
    pose.mkdir(parents=True)
    pose_file = pose / "cam01_000001.json"
    pose_file.write_text("{}")
    settings = ForcePoseSettings(video.name, 70)
    context = bridge.context_files(trial, video)
    files = [video, pose_file, *context]
    times = 2 + np.arange(100) / 50
    prepared = prepare_sequence(times, np.ones((100, 17, 2)), np.arange(100), 640, 480, settings)
    metadata = dict(prepared.metadata, signature_files=[str(path) for path in files],
                    context_files=[str(path) for path in context], pose_directory=str(pose),
                    pose_files=[str(pose_file)], input_signature=bridge.signature(settings, files),
                    settings=settings.to_dict(), time_basis="source_video_timestamps")
    output = tmp_path / "result"
    generate_force_reports(output, prepared, np.ones((100, 6)), 70, metadata)
    result = bridge.ForcePoseResult(output, output / "受力估算报告.html", output / "metadata.json", 100)
    return trial, video, pose, settings, result


@pytest.mark.parametrize("change", ["config", "trc", "pose_frame", "associated", "video", "mass"])
def test_new_or_changed_sources_invalidate_completed_result(tmp_path, change):
    trial, video, pose, settings, result = result_fixture(tmp_path)
    assert bridge.result_is_current(trial, settings, result)
    if change == "config":
        (trial / "Config.toml").write_text("[pose]\npose_model='Body_with_feet'\n")
    elif change == "trc":
        (trial / "pose-3d").mkdir()
        (trial / "pose-3d" / "new.trc").write_text("new timing reference")
    elif change == "pose_frame":
        (pose / "cam01_000002.json").write_text("{}")
    elif change == "associated":
        new = trial / "pose-associated" / "cam01_json"
        new.mkdir(parents=True)
        (new / "cam01_000001.json").write_text("{}")
    elif change == "video":
        video.write_bytes(b"replacement")
    else:
        settings = ForcePoseSettings(video.name, 72)
    assert not bridge.result_is_current(trial, settings, result)
    assert result.report_path.is_file()


def test_private_pose_cache_tracks_detection_settings_and_video(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "installed_pose2sim_version", lambda: "0.10.49")
    video = tmp_path / "cam01.mp4"
    video.write_bytes(b"first")
    first = bridge.private_pose_destination(tmp_path, video, {"pose": {"mode": "balanced"}})
    assert first == bridge.private_pose_destination(tmp_path, video, {"pose": {"mode": "balanced"}})
    assert first != bridge.private_pose_destination(tmp_path, video, {"pose": {"mode": "performance"}})
    monkeypatch.setattr(bridge, "installed_pose2sim_version", lambda: "0.10.51")
    assert first != bridge.private_pose_destination(tmp_path, video, {"pose": {"mode": "balanced"}})
    monkeypatch.setattr(bridge, "installed_pose2sim_version", lambda: "0.10.49")
    video.write_bytes(b"second")
    assert first != bridge.private_pose_destination(tmp_path, video, {"pose": {"mode": "balanced"}})


def test_private_preparation_does_not_create_a_pose2sim_batch_config(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    calls = []
    monkeypatch.setitem(sys.modules, "Pose2Sim.poseEstimation", SimpleNamespace(estimate_pose_all=calls.append))
    video = tmp_path / "videos" / "cam01.mp4"
    video.parent.mkdir()
    video.write_bytes(b"test video")
    destination = tmp_path / "forcepose" / "pose_input" / "test"
    (tmp_path / "Config.toml").write_text("[pose]\nrun_pose_editor=true\n", encoding="utf-8")
    bridge.prepare_private_pose(tmp_path, video, destination)
    assert (destination / "pose_input_config.toml").is_file()
    assert not list((tmp_path / "forcepose").rglob("Config.toml"))
    assert calls[0]["pose"]["pose_model"] == "Body_with_feet"
    assert not calls[0]["pose"]["run_pose_editor"]
    assert calls[0]["project"]["frame_range"] == "all"


def test_bundle_does_not_assume_matching_time_origins_or_retain_old_motion(tmp_path):
    trial, _, _, settings, result = result_fixture(tmp_path)
    kinematics = trial / "kinematics"
    kinematics.mkdir()
    motion = kinematics / "trial.mot"
    motion.write_text("test\ninDegrees=yes\nendheader\ntime hip_flexion_r\n0 1\n1 2\n")
    first = export_opensim_bundle(trial, result, settings)
    record = json.loads((first / "bundle.json").read_text(encoding="utf-8"))
    assert record["motion_timing"][0]["shared_time_reference_confirmed"] is False
    assert record["motion_timing"][0]["overlap_intervals"] == []
    assert len(record["force_files"]) == 1
    assert not list(first.glob("*.xml"))
    motion.unlink()
    second = export_opensim_bundle(trial, result, settings)
    assert second != first
    assert not list(second.glob("*.mot"))
    assert (first / "trial.mot").is_file()


def test_bundle_with_only_a_trc_filename_preserves_geometry_without_claiming_a_shared_clock(tmp_path, monkeypatch):
    trial, video, _, settings, result = result_fixture(tmp_path)
    trc = trial / "pose-3d" / "trial.trc"
    trc.parent.mkdir()
    trc.write_text("timing reference")
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    metadata.update(time_basis="pose2sim_frame_numbers", time_reference_files=[str(trc)],
                    context_files=[str(path) for path in bridge.context_files(trial, video)])
    metadata["signature_files"].append(str(trc))
    metadata["input_signature"] = bridge.signature(settings, [Path(path) for path in metadata["signature_files"]])
    result.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    kinematics = trial / "kinematics"
    geometry = kinematics / "Geometry"
    geometry.mkdir(parents=True)
    (geometry / "custom.vtp").write_text("test mesh")
    (kinematics / "model.osim").write_text("test model")
    (kinematics / "trial.mot").write_text("test\ninDegrees=yes\nendheader\ntime hip_flexion_r\n1 0\n2 1\n3 2\n")
    from pose2sim_pipeline_gui import results_export
    monkeypatch.setattr(results_export, "_copy_opensim_geometry", lambda _: None)
    folder = export_opensim_bundle(trial, result, settings)
    record = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    assert record["motion_timing"][0]["shared_time_reference_confirmed"] is False
    assert record["motion_timing"][0]["overlap_intervals"] == []
    assert (folder / "Geometry" / "custom.vtp").is_file()
    assert (folder / "model.osim").is_file()


def test_invalid_replacement_model_does_not_overwrite_previous_weights(tmp_path, monkeypatch):
    destination = tmp_path / "repo" / "checkpoint" / runtime.MODEL_NAME
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"previous weights")
    package = tmp_path / runtime.MODEL_NAME
    package.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(runtime, "WEIGHTS_PATH", destination)
    monkeypatch.setattr(runtime, "REPO_DIR", tmp_path / "repo")
    monkeypatch.setattr(runtime, "FORCEPOSE_PYTHON", Path(__file__))
    (tmp_path / "repo" / ".git").mkdir()
    monkeypatch.setattr(runtime, "check_forcepose_environment",
                        lambda: runtime.ForcePoseEnvironment(False, "尚缺模型", {"weights": False}))
    class RejectCheckpoint:
        def run(self, command, on_log):
            assert "--check" in command, "Installed components should not need network access"
            if "--check" in command:
                raise RuntimeError("invalid checkpoint")
        def check_cancelled(self):
            pass
    with pytest.raises(RuntimeError, match="invalid checkpoint"):
        runtime.install_forcepose(RejectCheckpoint(), lambda line: None, package)
    assert destination.read_bytes() == b"previous weights"
    assert not destination.with_suffix(".candidate.bin").exists()


def test_missing_weights_are_not_reported_as_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "FORCEPOSE_PYTHON", Path(__file__))
    monkeypatch.setattr(runtime, "REPO_DIR", tmp_path)
    (tmp_path / "common").mkdir()
    (tmp_path / "common" / "model_poseformer.py").write_text("# test")
    from subprocess import CompletedProcess
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: CompletedProcess([], 0, '{"weights":false,"cuda":true}', ""))
    status = runtime.check_forcepose_environment()
    assert not status.ready
    assert "尚缺官方模型" in status.message

"""Isolated, encoded test clips. No camera or real exposure timing is simulated as measured."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import shutil
import subprocess

import pytest

from pose2sim_pipeline_gui import (
    analysis_run, capture_media, lab_projects, paths, project_locations, trial_group,
    trial_recordings as recordings, workspace,
)
from pose2sim_pipeline_gui.capture_store import CaptureStore
from test_project_folders import isolated


CAPTURE = "a" * 32
LEFT, RIGHT = "1" * 32, "2" * 32
CAMERAS = {LEFT: 1, RIGHT: 2}


def digest(block):
    return hashlib.sha256(block).hexdigest()


@pytest.fixture
def take():
    w = workspace.ProjectWorkspace("连续跳 01")
    w.create()
    recordings.save_sheet(w, recordings.TrialSheet(("左", "右")))
    store = CaptureStore()
    store.begin(w, CAPTURE, CAMERAS, phones={LEFT: "手机甲", RIGHT: "手机乙"})
    return w, store


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    pytest.importorskip("av")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg unavailable")
    folder = tmp_path_factory.mktemp("encoder")
    for name, color in ((LEFT, "green"), (RIGHT, "white")):
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x96:r=60",
                        "-frames:v", "10", "-c:v", "libx264", "-bf", "0", "-movflags", "frag_keyframe+empty_moov",
                        str(folder / f"{name}.mp4")], check=True)
    return {key: (folder / f"{key}.mp4").read_bytes() for key in CAMERAS}


def export(folder, device, video, frames=10, capture=CAPTURE):
    folder.mkdir()
    files = {
        "video.mp4": video,
        "meta.json": json.dumps(dict(capture=capture, device=device, frames=frames)).encode(),
        "frames.jsonl": b"".join(json.dumps(dict(kind="sample", pts_us=round(i * 1e6 / 60))).encode() + b"\n"
                                   for i in range(frames)),
    }
    manifest = [dict(name=name, size=len(block), sha256=digest(block)) for name, block in files.items()]
    for name, block in files.items():
        (folder / name).write_bytes(block)
    (folder / "manifest.json").write_text(json.dumps(dict(files=manifest, capture=capture, device=device)))
    return manifest


def test_resume_duplicate_complete_reopen_and_time(take, tmp_path, videos):
    w, store = take
    folder = tmp_path / "phone"
    files = export(folder, LEFT, videos[LEFT])
    offsets = store.offer(CAPTURE, LEFT, files)
    assert not any(offsets.values())
    partial = videos[LEFT][:300]
    store.event(CAPTURE, LEFT, kind="recording")
    assert store.write(CAPTURE, LEFT, "video.mp4", 0, partial, digest(partial)) == 300
    store = CaptureStore()
    assert store.offer(CAPTURE, LEFT, files)["video.mp4"] == 300
    assert store.write(CAPTURE, LEFT, "video.mp4", 0, partial, digest(partial)) == 300
    with pytest.raises(ValueError, match="接收位置"):
        store.write(CAPTURE, LEFT, "video.mp4", 301, partial, digest(partial))
    assert store.status(CAPTURE)["devices"][LEFT]["received"] == 300
    result = store.import_files(CAPTURE, LEFT, folder)
    assert result["devices"][LEFT]["state"] == "published"
    assert result["devices"][LEFT]["events"][0]["kind"] == "recording"
    assert not recordings.assess(recordings.read_sheet(w.project_dir)).complete
    assert not lab_projects.videos(w.project_dir)
    assert store.import_files(CAPTURE, LEFT, folder) == result
    export(tmp_path / "right", RIGHT, videos[RIGHT])
    final = store.import_files(CAPTURE, RIGHT, tmp_path / "right")
    sheet = recordings.read_sheet(w.project_dir)
    assert recordings.inspect_sheet(w.project_dir, sheet, verify=True).complete
    assert [p.read_bytes() for p in lab_projects.videos(w.project_dir / "source")] == list(videos.values())
    assert len(lab_projects.videos(w.project_dir)) == 2
    store.event(CAPTURE, LEFT, kind="late_ack")
    assert store.list_for(w)[0]["devices"][LEFT]["events"][-1]["kind"] == "late_ack"
    for device, row in final["devices"].items():
        assert row["state"] == "published" and row["media"]["fps"] == pytest.approx(60)
        assert row["working"]["same_timeline"] and row["working"]["frames"] == 10
        for name in ("raw_pts.jsonl", "working_pts.jsonl"):
            readings = (store.evidence(w, CAPTURE) / device / name).read_text().splitlines()
            assert len(readings) == 10 and json.loads(readings[-1])["index"] == 9
        assert not (paths.WORKSPACE_ROOT / ".lab/captures" / CAPTURE / device / "video.mp4").exists()
    assert not list((paths.WORKSPACE_ROOT / ".lab/history").rglob("*.mp4"))


@pytest.mark.parametrize("problem", ["unknown", "wrong-manifest", "tamper", "oversized", "mismatch"])
def test_reject_wrong_or_conflicting_data(take, tmp_path, problem):
    w, store = take
    files = export(tmp_path / "f", LEFT, b"sample")
    with pytest.raises(ValueError):
        if problem == "unknown":
            store.offer(CAPTURE, "3" * 32, files)
        elif problem == "wrong-manifest":
            store.import_files(CAPTURE, RIGHT, tmp_path / "f")
        elif problem == "tamper":
            files[0]["name"] = "../video.mp4"
            store.offer(CAPTURE, LEFT, files)
        elif problem == "oversized":
            files[0]["size"] = 1 << 52
            store.offer(CAPTURE, LEFT, files)
        elif problem == "mismatch":
            store.offer(CAPTURE, LEFT, files)
            store.write(CAPTURE, LEFT, "video.mp4", 0, b"file", digest(b"xxxx"))
    assert not recordings.read_sheet(w.project_dir).recordings


def test_recover_checksum_failure_reject_conflict_and_duplicate_source(take, tmp_path, videos):
    w, store = take
    files = export(tmp_path / "f", LEFT, videos[LEFT])
    store.offer(CAPTURE, LEFT, files)
    with pytest.raises(ValueError, match="不同文件"):
        store.offer(CAPTURE, LEFT, [dict(f, sha256="0" * 64) for f in files])
    store.write(CAPTURE, LEFT, "video.mp4", 0, b"bad!", digest(b"bad!"))
    with pytest.raises(ValueError, match="手机原件不一致"):
        store.import_files(CAPTURE, LEFT, tmp_path / "f")
    resume = store.offer(CAPTURE, LEFT, files)
    assert not resume["video.mp4"] and resume["meta.json"]
    store.import_files(CAPTURE, LEFT, tmp_path / "f")
    export(tmp_path / "r", RIGHT, videos[LEFT])
    with pytest.raises(ValueError, match="重复"):
        store.import_files(CAPTURE, RIGHT, tmp_path / "r")
    assert len(recordings.read_sheet(w.project_dir).recordings) == 1


def test_bad_first_upload_can_be_recovered_manually_without_replacing_verified_media(take, tmp_path, videos):
    w, store = take
    export(tmp_path / "bad", LEFT, b"incomplete")
    with pytest.raises(ValueError, match="解码"):
        store.import_files(CAPTURE, LEFT, tmp_path / "bad")
    export(tmp_path / "good", LEFT, videos[LEFT])
    result = store.import_files(CAPTURE, LEFT, tmp_path / "good")
    assert result["devices"][LEFT]["state"] == "published"
    previous, = (paths.WORKSPACE_ROOT / ".lab/captures" / CAPTURE).glob("*.incomplete")
    assert (previous / "video.mp4").read_bytes() == b"incomplete"
    with pytest.raises(ValueError, match="已校验"):
        store.import_files(CAPTURE, LEFT, tmp_path / "bad")
    assert recordings.read_sheet(w.project_dir).recordings[0].path.read_bytes() == videos[LEFT]


def test_changed_assignment_does_not_attach_old_capture_times_to_new_input(take, tmp_path, videos):
    w, store = take
    for device in CAMERAS:
        export(tmp_path / device, device, videos[device])
        store.import_files(CAPTURE, device, tmp_path / device)
    original = recordings.read_sheet(w.project_dir)
    swapped = replace(original, recordings=tuple(replace(r, camera=3-r.camera) for r in original.recordings))
    recordings.save_sheet(w, swapped, original=original)
    past, = store.list_for(w)
    assert past["read_only"] and past["historical"]
    assert past["cameras"] == CAMERAS
    with pytest.raises(ValueError, match="其他录像"):
        store.finish(CAPTURE, RIGHT)


@pytest.mark.parametrize("valid_video", [False, True])
def test_incomplete_media_remains_in_inbox(take, tmp_path, videos, valid_video):
    w, store = take
    export(tmp_path / "bad", LEFT, videos[LEFT] if valid_video else b"incomplete", frames=13)
    with pytest.raises(ValueError, match="解码"):
        store.import_files(CAPTURE, LEFT, tmp_path / "bad")
    assert not recordings.read_sheet(w.project_dir).recordings
    assert (paths.WORKSPACE_ROOT / ".lab/captures" / CAPTURE / LEFT / "video.mp4").is_file()
    assert store.status(CAPTURE)["devices"][LEFT]["state"] == "error"


@pytest.mark.parametrize("case", ["consistent", "duplicate_sensor", "different_timeline", "varying_focus"])
def test_synthetic_timestamps_are_checked_against_file_and_sensor(tmp_path, videos, case):
    base = 10**9
    timeline = []
    for index in range(10):
        pts_us = round(index * 1e6 / 60)
        ns = base + pts_us * 1000
        timeline.append(dict(kind="sensor", sensor_ns=ns, exposure_ns=10000000, iso=200,
                             focus_diopters=1.58 if case == "varying_focus" and index == 3 else 1.55))
        timeline.append(dict(kind="sample", pts_us=pts_us, encoder_us=ns // 1000))
    if case == "duplicate_sensor":
        timeline.append(timeline[0])
    elif case == "different_timeline":
        timeline[5]["pts_us"] += 3000
    timeline.append(dict(kind="sensor", sensor_ns=ns+1000000, iso=300, focus_diopters=3.5))
    (tmp_path / "video.mp4").write_bytes(videos[LEFT])
    (tmp_path / "meta.json").write_text(json.dumps(dict(capture=CAPTURE, device=LEFT, frames=10,
            firstNs=base, lastNs=ns, timeSource="sensor_realtime")))
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in timeline))
    _, media = capture_media.check_phone(tmp_path, CAPTURE, LEFT)
    assert media["clock_verified"] == (case in ("consistent", "varying_focus"))
    if case == "varying_focus":
        assert "对焦 1.55–1.58 D" in media["warnings"][0] and "ISO" not in media["warnings"][0]
        assert media["sensor_ranges"]["iso"] == (200, 200)
    assert bool(media["warnings"]) == (case != "consistent")


def test_mobile_recording_after_next_take_and_explorer_move(take, tmp_path, videos):
    w, store = take
    assert not project_locations.synchronize().issues
    second = trial_group.derive(w, "连续跳 02")
    renamed = paths.project_dir("新名")
    w.project_dir.rename(renamed)
    assert project_locations.synchronize().moved[w.name] == "新名"
    moved = workspace.ProjectWorkspace("新名")
    export(tmp_path / "f", LEFT, videos[LEFT])
    result = store.import_files(CAPTURE, LEFT, tmp_path / "f")
    assert store.list_for(moved) == [result]
    assert recordings.read_sheet(moved.project_dir).recordings
    assert not store.list_for(second) and not recordings.read_sheet(second.project_dir).recordings
    clone = lab_projects.copy_project("复制", moved.project_dir)
    assert store.list_for(clone)[0]["read_only"]
    assert not store.list_for(moved)[0].get("read_only")


def test_move_and_reuse_name_does_not_target_copy(take, tmp_path, videos):
    w, store = take
    project_locations.synchronize()
    moved = paths.project_dir("真实项目")
    w.project_dir.rename(moved)
    shutil.copytree(moved, w.project_dir)
    assert project_locations.synchronize().issues
    export(tmp_path / "f", LEFT, videos[LEFT])
    with pytest.raises(ValueError):
        store.import_files(CAPTURE, LEFT, tmp_path / "f")
    assert not any(recordings.read_sheet(folder).recordings for folder in (moved, w.project_dir))


def test_protected_result_and_retry_after_failure(take, tmp_path, videos):
    w, store = take
    evidence = w.output_dir / "result.txt"
    evidence.write_bytes(b"important")
    export(tmp_path / "f", LEFT, videos[LEFT])
    with pytest.raises(ValueError, match="受保护"):
        store.import_files(CAPTURE, LEFT, tmp_path / "f")
    assert evidence.read_bytes() == b"important"
    assert store.status(CAPTURE)["devices"][LEFT]["state"] == "verified"
    evidence.rename(tmp_path / "backup")
    assert CaptureStore().retry(CAPTURE)["devices"][LEFT]["state"] == "published"


def test_parallel_transfer_and_failure_on_publish(take, tmp_path, videos, monkeypatch):
    w, store = take
    for device in CAMERAS:
        export(tmp_path / device, device, videos[device])
    original = analysis_run._move

    def fail(src, dst, expected):
        if dst == w.project_dir / "videos" and src.is_relative_to(paths.WORKSPACE_ROOT / ".lab/runs"):
            raise PermissionError("工作副本占用")
        return original(src, dst, expected)

    monkeypatch.setattr(analysis_run, "_move", fail)
    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(store.import_files, CAPTURE, device, tmp_path / device) for device in CAMERAS]
    assert sum(f.exception() is None for f in tasks) == 1
    assert len(recordings.read_sheet(w.project_dir).recordings) == 1
    monkeypatch.setattr(analysis_run, "_move", original)
    store.retry(CAPTURE)
    assert recordings.inspect_sheet(w.project_dir, recordings.read_sheet(w.project_dir), verify=True).complete

"""Exercise saved results without running an inference engine or depending on user data."""

from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import threading

import numpy as np
import pytest

from pose2sim_pipeline_gui import forcepose_bridge as bridge, lab_force as force
from pose2sim_pipeline_gui.forcepose_data import ForcePoseSettings, file_hash, prepare_sequence
from pose2sim_pipeline_gui.forcepose_report import export_opensim_bundle, export_saved_reports, generate_force_reports


def _workspace(monkeypatch, root):
    repo = root / "tools/forcepose"
    monkeypatch.setattr(bridge, "PROJECTS_DIR", root / "projects")
    monkeypatch.setattr(bridge, "OUTPUTS_DIR", root / "outputs")
    monkeypatch.setattr(bridge, "REPO_DIR", repo)
    monkeypatch.setattr(bridge, "WEIGHTS_PATH", repo / "checkpoint/test.bin")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _case(tmp_path, monkeypatch, *, gaps=False, raw=False, camera="cam01.mp4", motion_gap=False):
    """25 Hz motion, 50 Hz predictions, 2 s origin. Camera has a +3 frame offset."""
    root = tmp_path / "original"
    _workspace(monkeypatch, root)
    trial = root / "projects/project/test"
    video = trial / "videos" / camera
    _write(video, camera)
    settings = ForcePoseSettings(camera, 65.4, start_seconds=2)
    bridge.save_settings(trial, settings)
    fps = 25
    ids = np.arange(50, 101)
    if gaps:
        ids = np.r_[ids, ids + 100]
    offset = 0 if raw else 3
    folder = video.stem + "_json"
    pose = trial / ("pose" if raw else "pose-associated") / folder
    for n in ids:
        text = json.dumps({"people": [{"pose_keypoints_2d": [int(n), 10, 1]}]})
        _write(trial / "pose" / folder / f"{n + offset:06d}.json", text)
        if not raw:
            _write(trial / "pose-sync" / folder / f"{n:06d}.json", text)
            _write(pose / f"{n:06d}.json", text)
    trc = trial / "pose-3d/trial.trc"
    motion = trial / "kinematics/trial.mot"
    if not raw:
        _write(trc, "trial\nDataRate\tUnits\tNumMarkers\n25\tm\t1\nFrame#\tTime\tWrist\n\t\tX\tY\tZ\n"
               + "".join(f"{n}\t{n / fps}\t0\t0\t1\n" for n in ids))
        _write(motion, "test\ninDegrees=yes\nendheader\ntime hip_flexion_r\n"
               + "".join(f"{n / fps} 20\n" for n in ids[:-1] if not motion_gap or n != 75))
    files = sorted(pose.glob("*.json"))
    context = bridge.context_files(trial, video)
    model = bridge.REPO_DIR / "common/model_poseformer.py"
    _write(model, "# test model")
    _write(bridge.WEIGHTS_PATH, "test weights")
    # Reproduce the v1 installer signature under a path different from the running package.
    package = root / "installation/pose2sim_pipeline_gui"
    package.mkdir(parents=True, exist_ok=True)
    code = [bridge.WORKER, Path(bridge.__file__), Path(bridge.__file__).with_name("forcepose_data.py")]
    old_code = [Path(shutil.copy2(path, package)) for path in code]
    inputs = [video, *files, *context, bridge.WEIGHTS_PATH, model, *old_code]
    metadata = dict(
        settings=settings.to_dict(), input_signature=bridge.signature(settings, inputs),
        signature_files=list(map(str, inputs)), context_files=list(map(str, context)),
        adapter_version=bridge.ADAPTER_VERSION, pose_directory=str(pose), pose_files=list(map(str, files)),
        source_video=str(video), source_frame_offset=offset, force_channels=force.CHANNELS,
        model_sha256=file_hash(bridge.WEIGHTS_PATH), model_name=bridge.WEIGHTS_PATH.name,
        time_basis="source_video_timestamps" if raw else "pose2sim_frame_numbers",
        time_reference_files=[] if raw else list(map(str, context)),
    )
    prepared = prepare_sequence(ids / fps, np.ones((len(ids), 17, 2)), ids + offset, 640, 480, settings)
    n = len(prepared.times)
    meta = dict(prepared.metadata, **metadata, sample_count=n)
    forces = np.tile(np.arange(n, dtype=np.float32)[:, None], (1, 6)) / 7
    out = bridge.result_root(trial, camera) / "run"
    generate_force_reports(out, prepared, forces, settings.mass_kg, meta)
    _write(out.parent / "latest.json", '{"run": "run"}')
    return trial, settings, out, motion


def test_nonzero_start_different_rates_and_export(tmp_path, monkeypatch):
    trial, settings, out, motion = _case(tmp_path, monkeypatch)
    data = force.load_force(trial, motion=motion)
    assert data.current and data.linked and data.intervals == ((2.0, 3.96),)
    assert data.settings == force.settings_for_camera(trial, "cam01.mp4") == settings
    assert force.settings_for_camera(trial, "cam02.mp4") is None
    assert data.source_frames[1] == 53.5 and data.segments[0] == 1
    assert data.edge.sum() == 80 and not data.edge[40]
    assert data.index_at(1.99) is None and data.index_at(4.01) is None
    assert data.index_at(3.96, linked=True) == data.peak(linked=True) == 98
    assert data.index_at(4.0) == data.peak() == 100 and data.index_at(4.0, linked=True) is None
    np.testing.assert_allclose(data.values("N/kg") * settings.mass_kg, data.values("N"), rtol=2e-7)
    with pytest.raises(ValueError):
        data.values("kg")
    bundle = export_opensim_bundle(trial, data.result, settings)
    record = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert record["motion_timing"] == [{"file": "trial.mot", "start": 2.0, "end": 3.96,
                                        "shared_time_reference_confirmed": True, "overlap_intervals": [[2.0, 3.96]]}]
    assert file_hash(bundle / "forcepose_forces_001.sto") == file_hash(out / "forcepose_forces_001.sto")


def test_motion_and_force_gaps_are_separate(tmp_path, monkeypatch):
    trial, _, _, motion = _case(tmp_path, monkeypatch, gaps=True, motion_gap=True)
    data = force.load_force(trial, motion=motion)
    assert data.intervals == ((2, 2.96), (3.04, 4), (6, 7.96))
    assert data.index_at(3, linked=True) is None and data.index_at(3) == 50
    assert data.index_at(5) is None and data.index_at(5, linked=True) is None
    assert data.motion_index([1.99, 2.03, 2.95, 2.961, 3.03, 3.06], 2.0) == 1
    assert data.motion_index([1.99, 2.03, 2.95, 2.961, 3.03, 3.06], 2.96) == 2
    assert data.motion_index([1.99, 2.03, 2.95, 2.961, 3.03, 3.06], 3.04) == 5
    assert data.motion_index([1.99, 2.98, 3.03, 3.06], 2.96) is None
    assert data.motion_index([2.5, 3.0, 3.5], 3.0) is None
    assert data.motion_index([], 2.96) is None
    assert data.motion_index([2.0, np.nan], 2.0) is None
    # A clipped motion segment may start or end between original force samples.
    clipped = replace(data, intervals=((2.011, 2.049),))
    assert clipped.index_at(2.011, linked=True) == 1 and clipped.index_at(2.049, linked=True) == 2
    assert clipped.motion_index([2.0, 2.06], 2.02) is None
    assert data.segments[101] == 2 and data.edge.sum() == 160
    trc = trial / "pose-3d/trial.trc"
    assert force.load_force(trial, motion=trc).intervals == ((2, 4), (6, 8))


def test_camera_specific_result_and_raw_detection_without_ik(tmp_path, monkeypatch):
    trial, first, _, _ = _case(tmp_path, monkeypatch, raw=True)
    _, second, _, motion = _case(tmp_path, monkeypatch, raw=True, camera="cam02.mp4")
    assert force.settings_for_camera(trial, first.camera) == first
    assert force.settings_for_camera(trial, second.camera) == second
    assert force.load_force(trial).settings == second
    data = force.load_force(trial, first, motion=motion)
    assert data.current and not data.linked and data.peak(linked=True) is None
    assert data.index_at(2, linked=True) is None and data.index_at(2) == 0
    assert force.load_force(trial, replace(first, camera="missing.mp4")) is None
    stop = threading.Event()
    stop.set()
    assert force.load_force(trial, stop=stop) is None


def test_moved_workspace_old_installer_and_history(tmp_path, monkeypatch):
    trial, settings, out, motion = _case(tmp_path, monkeypatch)
    # v0.6.1 saved no CSV fingerprint. Validation still checks all force rows against STO.
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    del meta["csv_sha256"]
    del meta["motion_sha256"]
    _write(out / "metadata.json", json.dumps(meta))
    moved = tmp_path / "moved"
    root = tmp_path / "original"
    _workspace(monkeypatch, moved)
    for name in ("projects", "outputs", "tools"):
        shutil.copytree(root / name, moved / name)
    _write(root / "installation/pose2sim_pipeline_gui/forcepose_worker.py", "obsolete")
    trial, motion = (moved / path.relative_to(root) for path in (trial, motion))
    result = force.load_force(trial, motion=motion)
    assert result.current and result.linked
    for changed in (replace(settings, mass_kg=55), replace(settings, start_seconds=1)):
        history = force.load_force(trial, changed, motion=motion)
        assert history.settings == settings and not history.current and not history.linked
    _write(trial / "videos/cam01.mp4", "changed video")
    history = force.load_force(trial, motion=motion)
    assert not history.current and not history.linked and history.index_at(2) == 0
    with pytest.raises(ValueError):
        export_opensim_bundle(trial, history.result, settings)


def test_replacing_angles_under_the_same_motion_name_keeps_the_independent_estimate(tmp_path, monkeypatch):
    trial, _, out, motion = _case(tmp_path, monkeypatch)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["motion_sha256"] == {motion.name: file_hash(motion)}
    assert force.load_force(trial, motion=motion).linked
    _write(motion, motion.read_text().replace(" 20\n", " 50\n"))
    data = force.load_force(trial, motion=motion)
    assert data.current and not data.linked
    assert force.load_force(trial, motion=trial / "pose-3d/trial.trc").linked
    bundle = export_opensim_bundle(trial, data.result, data.settings)
    timing = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))["motion_timing"][0]
    assert not timing["shared_time_reference_confirmed"] and not timing["overlap_intervals"]


def test_rebuild_standalone_history_preserves_all_saved_measurements_and_old_reports(tmp_path, monkeypatch):
    from openpyxl import load_workbook

    trial, settings, out, motion = _case(tmp_path, monkeypatch, gaps=True)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    del meta["csv_sha256"]
    del meta["motion_sha256"]
    meta["source_frame_offset"] = None
    _write(out / "metadata.json", json.dumps(meta))
    csv = out / "力时序.csv"
    _write(csv, re.sub(r"^([\d.]+,\d+,)[\d.]+,", r"\1,", csv.read_text(encoding="utf-8-sig"), flags=re.M))
    _write(out / "受力估算报告.html", "legacy")
    _write(out / "受力估算.xlsx", "edited legacy spreadsheet")
    _write(bridge.WEIGHTS_PATH, "other weights")
    old = {p: file_hash(p) for p in (*out.iterdir(), out.parent / "latest.json")}
    data = force.load_force(trial, motion=motion)
    assert not data.current and data.settings == settings and np.isnan(data.source_frames).all()
    web = export_saved_reports(data)
    assert web.parent.parent == out.parent / "独立报告" and web.parent != out
    html = web.read_text(encoding="utf-8")
    assert 'value="sides" aria-pressed="true"' in html and 'value="total"' in html
    samples = json.loads(re.search(r'id="samples">(.*?)</script>', html).group(1))
    assert samples["starts"] == [0, 101] and samples["times"] == data.times.tolist()
    assert samples["source_frames"] == [None] * len(data.times)
    assert np.array_equal(samples["newtons"], data.newtons)
    assert np.array_equal(samples["per_kg"], data.per_kg)
    assert file_hash(web.parent / csv.name) == old[csv]
    with closing(load_workbook(web.parent / "受力估算.xlsx", read_only=True)) as workbook:
        assert workbook["力时序"].max_row == len(data.times) + 1
        assert workbook["地面反作用力估算"]["E4"].value == pytest.approx(samples["totals"][-1][1])
    assert export_saved_reports(data) != web and web.is_file()
    assert old == {p: file_hash(p) for p in (*out.iterdir(), out.parent / "latest.json")}


@pytest.mark.parametrize("changed", ["metadata.json", "力时序.csv", "forcepose_forces_001.sto", "selection"])
def test_rebuild_refuses_files_changed_since_read(tmp_path, monkeypatch, changed):
    trial, _, out, _ = _case(tmp_path, monkeypatch)
    data = force.load_force(trial)
    if changed == "selection":
        data = replace(data, newtons=data.newtons + 1)
    else:
        _write(out / changed, "truncated")
    with pytest.raises(ValueError, match="受力记录"):
        export_saved_reports(data)
    assert not (out.parent / "独立报告").exists()


def test_rebuild_does_not_publish_a_report_if_source_changes_during_export(tmp_path, monkeypatch):
    from pose2sim_pipeline_gui import forcepose_report

    trial, _, out, _ = _case(tmp_path, monkeypatch)
    data = force.load_force(trial)

    def change_during_export(*_args):
        _write(out / "forcepose_forces_001.sto", "changed")
        return "unfinished"

    monkeypatch.setattr(forcepose_report, "_force_page", change_during_export)
    with pytest.raises(ValueError, match="导出期间"):
        export_saved_reports(data)
    assert not list((out.parent / "独立报告").iterdir())


def test_no_pairing_with_different_trial_trc_or_conflicting_sync(tmp_path, monkeypatch):
    trial, _, out, motion = _case(tmp_path, monkeypatch)
    for other in (trial / "kinematics/other.mot", trial.parent / "other/kinematics/trial.mot"):
        _write(other, motion.read_text())
        data = force.load_force(trial, motion=other)
        assert data.current and not data.linked
    _write(trial / "pose-sync/cam01_json/000075.json", '{"people":[]}')
    assert not force.load_force(trial, motion=motion).linked
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    meta["source_video"] = str(trial.parent / "other/videos/cam01.mp4")
    _write(out / "metadata.json", json.dumps(meta))
    assert force.load_force(trial) is None
    _write(out.parent / "latest.json", '{"run": "../different"}')
    assert force.load_force(trial) is None


def test_corrupt_or_incomplete_samples_are_never_read_as_history(tmp_path, monkeypatch):
    trial, _, out, _ = _case(tmp_path, monkeypatch)
    csv = out / "力时序.csv"
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    _write(csv, "\n".join(lines))
    assert force.load_force(trial) is None  # SHA-256 detects an otherwise parseable replacement.
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    del meta["csv_sha256"]
    _write(out / "metadata.json", json.dumps(meta))
    assert force.load_force(trial).current
    for col, value in ((0, "2.003"), (1, "2"), (2, "53.6"), (3, "nan"), (4, "-2"), (-1, "False")):
        row = lines[2].split(",")
        row[col] = value
        _write(csv, "\n".join([*lines[:2], ",".join(row), *lines[3:]]))
        assert force.load_force(trial) is None
    _write(csv, "\n".join(lines[:-1]))
    assert force.load_force(trial) is None
    _write(csv, "\n".join(lines).replace("Fy1_N", "Fx1_N"))
    assert force.load_force(trial) is None
    _write(csv, "\n".join(lines))
    sto = out / "forcepose_forces_001.sto"
    _write(sto, sto.read_text().replace("force1_y", "force1_z"))
    assert force.load_force(trial) is None


def _subjects(web):
    text = web.read_text(encoding="utf8")
    return json.loads(re.search(r'id="records">(.*?)</script>', text).group(1))


def test_web_and_excel_use_only_the_same_linked_original_samples(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from pose2sim_pipeline_gui import paths, report

    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    trial, settings, _, motion = _case(tmp_path, monkeypatch, gaps=True, motion_gap=True)
    data = force.load_force(trial, motion=motion)
    web, book = report.generate_reports(trial, tmp_path / "reports", selected=motion, force_settings=settings)
    payload = _subjects(web)[0]["force"]
    assert payload["starts"] == [0, 49, 98]
    assert len(payload["times"]) == 197 and payload["times"][-1] == 7.96
    assert 3 not in payload["times"] and 8 not in payload["times"]
    assert payload["times"][payload["peaks"][1]] == data.times[data.peak(1, linked=True)]
    workbook = load_workbook(book, data_only=True)
    summary = workbook["地面反作用力估算"]
    assert (summary["A2"].value, summary["B2"].value) == (settings.camera, settings.mass_kg)
    assert (summary["C4"].value, summary["D4"].value) == ("总力", "垂直 Y")
    assert [summary[f"C{i}"].value for i in (2, 3)] == ["左侧估算", "右侧估算"]
    assert summary["G2"].value == 7.96
    assert summary["E4"].value == pytest.approx(payload["totals"][-1][1])
    assert summary["E2"].value == pytest.approx(payload["newtons"][-1][1])
    detail = workbook["受力明细"]
    assert detail.max_row == 198 and detail["B51"].value == 2 and detail["B100"].value == 3
    assert [row[0].value for row in detail.iter_rows(min_row=2)] == payload["times"]
    assert detail["G198"].value == pytest.approx(summary["E2"].value)
    assert detail["M198"].value == pytest.approx(summary["F2"].value)
    assert detail["S198"].value == pytest.approx(summary["E4"].value)
    assert detail["V198"].value == pytest.approx(summary["F4"].value)
    assert 'value="sides" aria-pressed="true"' in web.read_text(encoding="utf-8")


def test_total_is_sum_at_each_instant_not_sum_of_separate_peaks(tmp_path):
    from openpyxl import load_workbook

    settings = ForcePoseSettings("sample.mp4", 75)
    times = np.arange(100) / 50
    pose = prepare_sequence(times, np.ones((100, 17, 2)), np.arange(100), 640, 480, settings)
    values = np.zeros((len(times), 6), dtype=np.float32)
    values[20, 1], values[40, 4] = 9, 8
    values[60] = [-2, 6, -4, 1, 5, 3]
    generate_force_reports(tmp_path, pose, values, settings.mass_kg, dict(pose.metadata, settings=settings.to_dict()))
    html = (tmp_path / "受力估算报告.html").read_text(encoding="utf8")
    assert 'value="sides" aria-pressed="true"' in html
    data = json.loads(re.search(r'id="samples">(.*?)</script>', html).group(1))
    assert data["peaks"][1] == 20 and data["peaks"][4] == 40
    assert data["total_peaks"][1] == 60 and data["totals"][60] == [-75, 825, -75]
    assert data["totals_per_kg"][60] == [-1, 11, -1]
    with closing(load_workbook(tmp_path / "受力估算.xlsx", read_only=True)) as workbook:
        summary = workbook["地面反作用力估算"]
        assert [summary[f"{col}4"].value for col in "CDEFG"] == ["总力", "垂直 Y", 825, 11, 1.2]
        detail = workbook["力时序"]
        row = dict(zip([c.value for c in detail[1]], [c.value for c in detail[62]]))
        assert row["垂直 Y 总力 (N)"] == row["Fy1_N"] + row["Fy2_N"] == 825


def test_export_requires_per_motion_pairing_and_handles_opt_out_or_broken_data(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from pose2sim_pipeline_gui import paths, report

    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(report, "_copy_report_videos", lambda *args: [])
    trial, settings, out, motion = _case(tmp_path, monkeypatch)
    target = tmp_path / "reports"
    other = motion.with_name("unrelated.mot")
    _write(other, motion.read_text())
    web, book = report.generate_reports(trial, target)
    first, second = _subjects(web)
    assert first["force"]["camera"] == settings.camera and "force" not in second
    with closing(load_workbook(book, read_only=True)) as workbook:
        assert "01_受力明细" in workbook.sheetnames and "02_受力明细" not in workbook.sheetnames
    for choice in (False, replace(settings, mass_kg=70)):
        web, book = report.generate_reports(trial, target, selected=motion, force_settings=choice)
        assert "force" not in _subjects(web)[0]
        with closing(load_workbook(book, read_only=True)) as workbook:
            assert "受力明细" not in workbook.sheetnames
    _write(out / "力时序.csv", "truncated")
    web, book = report.generate_reports(trial, target, selected=motion)
    with closing(load_workbook(book, read_only=True)) as workbook:
        assert "force" not in _subjects(web)[0] and "统计摘要" in workbook.sheetnames


def test_prior_storage_only_bridge_version_rechecks_entire_manifest(tmp_path, monkeypatch):
    trial, settings, out, motion = _case(tmp_path, monkeypatch)
    meta = json.loads((out/"metadata.json").read_text(encoding="utf-8"))
    source = next(Path(name) for name in meta["signature_files"] if name.endswith("forcepose_bridge.py"))
    current = file_hash(Path(bridge.__file__))
    assert current in force._BRIDGE_V1
    _write(source, "old adapter location code")
    meta["input_signature"] = bridge.signature(settings, list(map(Path,meta["signature_files"])))
    _write(out/"metadata.json",json.dumps(meta))
    assert not force.load_force(trial,motion=motion).current
    monkeypatch.setattr(force, "_BRIDGE_V1", (current, file_hash(source)))
    source.unlink()
    assert force.load_force(trial,motion=motion).linked
    _write(trial/"videos"/settings.camera,"different recording")
    assert not force.load_force(trial,motion=motion).current

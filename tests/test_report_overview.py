from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from pose2sim_pipeline_gui.mot import MotData, read_mot
from pose2sim_pipeline_gui.report import generate_reports
from pose2sim_pipeline_gui.report_metrics import summarize, rom_difference


def motion(tmp_path, l, r, times, **extra):
    frame = pd.DataFrame({"time": times, "knee_angle_l": l, "knee_angle_r": r, **extra})
    return MotData(tmp_path / "test.mot", True, frame)


def test_difference_requires_same_samples_and_independent_angles(tmp_path):
    mot = motion(tmp_path, [0, 30, 60], [50, 30, 10], [1, 2, 4])
    s = summarize(mot)
    assert s.duration == 3 and s.coverage == 1
    l, r = s.pairs[0]
    assert l.high == 2 and r.high == 0
    assert rom_difference(l, r) == 20
    assert l.peak == 0 and l.speed[l.peak] == 30
    assert r.peak == 0 and r.speed[r.peak] == -20
    mot.frame.loc[1, "knee_angle_l"] = np.nan
    s = summarize(mot)
    assert s.coverage == pytest.approx(5/6)
    assert rom_difference(*s.pairs[0]) is None and s.pairs[0][0].peak is None
    mot.frame.loc[1, "knee_angle_l"] = 30
    mot.path.with_suffix(".osim").write_text(
        '<model><Coordinate name="knee_angle_r"/><Coordinate name="knee_angle_l"><locked>true</locked></Coordinate></model>')
    assert rom_difference(*summarize(mot).pairs[0]) is None


def test_crossing_and_time_gaps(tmp_path):
    m = motion(tmp_path, [170, 179, -179, -177, -166], [0, 1, 2, 3, 4], [0, 1, 2, 10, 11])
    s = summarize(m)
    c = s.channels["knee_angle_l"]
    assert c.wrap and c.rom is None and s.gaps == (3,)
    assert np.isnan(c.speed[2:4]).all() and np.nanmax(abs(c.speed)) <= 11.0001
    assert rom_difference(*s.pairs[0]) is None
    m.frame.loc[2, "time"] = 1
    with pytest.raises(ValueError, match="时间戳"):
        summarize(m)


def test_report_formats_identical_and_preserve_archived_files(tmp_path, monkeypatch):
    import pose2sim_pipeline_gui.paths as paths
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    root = tmp_path / "case & analysis"
    folder = root / "kinematics"
    folder.mkdir(parents=True)
    mot = folder / "P1.mot"
    mot.write_text("inDegrees=no\nendheader\ntime knee_angle_l knee_angle_r pelvis_tx pelvis_ty pelvis_tz\n"
                   "1 0 0 0 0 0\n2 1 -0.5 2 0 0\n3 2 -1 3 0 0\n")
    (folder / "_ik_marker_errors.sto").write_text("endheader\ntime marker_error_RMS marker_error_max\n"
                                                 "1 0.01 0.02\n2 0.02 0.04\n3 0.03 0.06\n")
    out = tmp_path / "output"
    web, book = generate_reports(root, out)
    html = web.read_text(encoding="utf8")
    assert "@@" not in html and "NaN" not in html
    payload = json.loads(re.search(r'id="records">(.*?)</script>', html).group(1))[0]
    assert payload["fit"] == pytest.approx([2,6])
    assert payload["space"]["speed"] == [2,1.5,1]
    assert "case &amp; analysis" in html and "currentTime" not in html
    channels = summarize(read_mot(mot)).channels
    workbook = load_workbook(book, data_only=True)
    assert workbook["双侧对照"]["D2"].value == pytest.approx(np.degrees(1))
    assert workbook["骨盆原点"]["F2"].value == 2
    for i, c in enumerate(payload["axes"], 2):
        expected = channels[c["key"]]
        assert c["rom"] == pytest.approx(expected.rom)
        assert c["speed"] == pytest.approx(expected.speed)
        assert workbook["统计摘要"][f"I{i}"].value == pytest.approx(expected.rom)
        assert workbook["统计摘要"][f"J{i}"].value == pytest.approx(abs(expected.speed[expected.peak]))
    before = web.read_bytes(), book.read_bytes()
    selected, other = generate_reports(root, out, selected=mot, only=0, focus=("knee_angle_l", "speed", 2))
    assert selected != web and not other.exists()
    assert '"focus":["knee_angle_l","speed",2]' in selected.read_text(encoding="utf8")
    assert before == (web.read_bytes(), book.read_bytes())


def test_marker_quality_and_missing_data(tmp_path, monkeypatch):
    import pose2sim_pipeline_gui.paths as paths
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    folder = tmp_path/"kinematics"
    folder.mkdir()
    path = folder / "single.mot"
    path.write_text("inDegrees=yes\nendheader\ntime knee_angle_l\n0 0\n1 nan\n")
    (folder/"_ik_marker_errors.sto").write_text("endheader\n")
    (tmp_path/"logs.txt").write_text("  Frames 10 to 32, 60 to 81 were not interpolated.\n")
    s = summarize(read_mot(path))
    assert s.fit is None and not s.pairs
    assert s.channels["knee_angle_l"].rom is None
    web, _ = generate_reports(tmp_path, tmp_path/"outputs")
    page = web.read_text(encoding="utf8")
    assert '"speed":[null,null]' in page and '"space":null' in page
    assert "按标记点累计 2 段" in page

"""Show the chosen alignment and counts in the existing result and quality views."""
from contextlib import closing
import json
from types import SimpleNamespace

from openpyxl import load_workbook
import pytest

from pose2sim_pipeline_gui import paths, report
from pose2sim_pipeline_gui.report_subframe import alignment_record
from pose2sim_pipeline_gui.subframe import RECORD as FILE


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    folder = tmp_path / "对齐副本"
    (folder / "kinematics").mkdir(parents=True)
    (folder / "kinematics" / "sample.mot").write_text(
        "inDegrees=yes\nendheader\ntime knee_angle_r knee_angle_l\n0 10 20\n0.1 20 30\n0.2 35 40\n"
    )
    (folder / FILE).parent.mkdir()
    return folder


def record(folder, **fields):
    payload = dict(version=1, method="linear_observation_v1", strategy="auto", timing_method="event_offset",
                   source="测试 & 样本", cameras=["cam01", "cam02"], reference="cam01", fps=10, frame_count=3,
                   summary=dict(observed=100, estimated=40, missing=16, fallback=22, reasons={}),
                   frames=[{}, {}, {}])
    payload.update(fields)
    (folder / FILE).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_normal_layout_and_grades_preserved_with_alignment_counts(trial):
    out = trial.parent / "out"
    assert alignment_record(trial) is None
    web, book = report.generate_reports(trial, out)
    original = report.quality_diagnostics_for_project(trial)
    assert "对齐方法" not in web.read_text(encoding="utf-8")
    with closing(load_workbook(book)) as sheets:
        names = sheets.sheetnames
        assert "对齐方法" not in [c.value for c in sheets["记录说明"][1]]
    record(trial)
    web, book = report.generate_reports(trial, out)
    updated = report.quality_diagnostics_for_project(trial)
    assert updated.confidence == original.confidence
    assert report.diagnostic_issue_lines(updated) == report.diagnostic_issue_lines(original)
    page = web.read_text(encoding="utf-8")
    assert "试算" not in page and "对齐方法　自动选择" in page
    assert page.index('id="quality"') < page.index("测试 &amp; 样本")
    assert "参考机位 cam01" in page and str(trial.parent) not in page
    assert "保留点 100" in page and "估计点 40" in page and "缺测 16" in page
    with closing(load_workbook(book)) as sheets:
        assert sheets.sheetnames == names
        facts = {row[1]: row[2] for row in sheets["质量诊断"].values}
        assert facts["来源试次"] == "测试 & 样本" and "估计点 40" in facts["二维关键点"]
        header, row = list(sheets["记录说明"].values)
        assert dict(zip(header, row))["对齐方法"] == "自动选择"


def test_selected_exports_preserve_zero_and_source_is_text(trial):
    record(trial, source="=1+2", strategy="linear", timing_method="mapped_sensor",
           summary=dict(observed=140, estimated=0, missing=16, fallback=62, reasons={}))
    motion, = (trial / "kinematics").glob("*.mot")
    web, book = report.generate_reports(trial, trial.parent / "out", selected=motion, only=0)
    page = web.read_text(encoding="utf-8")
    assert "设备时间同步" in page and "对齐方法　线性插值" in page and "估计点 0" in page
    assert not book.exists()
    report.generate_reports(trial, trial.parent / "out", selected=motion, only=1)
    with closing(load_workbook(book)) as sheets:
        facts = {cells[1].value: cells[2] for cells in sheets["质量诊断"].rows}
        assert facts["来源试次"].value == "=1+2" and facts["来源试次"].data_type == "s"
        assert "估计点 0" in facts["二维关键点"].value


@pytest.mark.parametrize("change", [
    {"source": "../../other"}, {"version": 33}, {"reference": "missing"},
    {"summary": dict(observed=100, estimated=40, missing=17, fallback=22)},
    {"summary": dict(observed=100, estimated=40, missing=16, fallback=101)},
])
def test_untrusted_metadata_never_exposes_path_or_false_counts(trial, change):
    record(trial, **change)
    info = alignment_record(trial)
    assert info.method == "待核对" and not info.source and info.estimated is None


def test_broken_json_does_not_fabricate_a_method(trial):
    (trial / FILE).write_text("{", encoding="utf-8")
    web, book = report.generate_reports(trial, trial.parent / "out")
    assert "对齐方法　待核对" in web.read_text(encoding="utf-8")
    with closing(load_workbook(book)) as sheets:
        facts = {row[1]: row[2] for row in sheets["质量诊断"].values}
        assert facts["对齐方法"] == "待核对" and "二维关键点" not in facts


@pytest.mark.parametrize("layer, title", [("pose", "原始识别点复核"), ("pose-associated", "对齐后关键点复核")])
def test_quality_review_identifies_which_layer_was_checked(trial, layer, title):
    from pose2sim_pipeline_gui.analysis_quality import _hashes, diagnostics
    record(trial)
    quality = dict(files=_hashes(trial), review=dict(layer=layer, intervals=1, counts={"跳变": 1}),
                   segments={}, motion={}, joint_residual_px={}, interpolated_ranges=[])
    (trial / "kinematics" / "motionlab_quality.json").write_text(json.dumps(quality), encoding="utf-8")
    item, = diagnostics(trial, include_fit=False)
    assert item[1] == title and "原分析" in item[-1]


def test_viewer_shows_the_active_method_without_an_extra_panel(trial, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel
    from pose2sim_pipeline_gui.lab_results import Results
    app = QApplication.instance() or QApplication([])
    record(trial)
    ui = Results(SimpleNamespace(preview=lambda _: None))
    ui.setAttribute(Qt.WA_DontShowOnScreen)
    try:
        ui.refresh(trial)
        assert "对齐方法　自动选择" in ui.motion.currentText()
        ui.set_view(3)
        assert any("保留点 100" in w.text() for w in ui.details.findChildren(QLabel))
        ui.refresh(trial.parent / "普通分析")
        assert "对齐方法" not in ui.motion.currentText()
    finally:
        ui.close()
        ui.deleteLater()
        app.processEvents()

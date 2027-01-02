"""Capture summaries may compare device-local events only within the same take."""
from copy import deepcopy
from types import SimpleNamespace

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton, QPlainTextEdit

from pose2sim_pipeline_gui.capture_summary import capture_summary, start_details
from pose2sim_pipeline_gui.lab_capture import CapturePage
from pose2sim_pipeline_gui.timing_report import ReportView


def sample():
    a = dict(meta=dict(timeSource="sensor_realtime", startRxNs=450_000_000,
                       targetNs=500_000_000,firstNs=512_000_000),
             media=dict(clock_verified=True,frames=120,host_mapped=120,sensor_matches=120,
                        width=1280,height=720,fps=60.),state="published",message="完成",
             events=[dict(kind="start",target=700_000_000,atNs=500_000_000)])
    b = dict(meta=dict(timeSource="host_receive"),media=dict(timeSource="host_receive",frames=60,
             width=960,height=540,fps=30.),state="published",message="完成",events=[dict(kind="offline")])
    return dict(plan=["前方 <手机>", "侧面"], cameras={"a":1,"b":2}, devices={"a":a,"b":b},
                data=dict(local={"b":{}}),capture="sample",created_ns=1_800_000_000_000_000_000)


def test_device_deltas_have_a_common_time_base():
    data = sample()
    a, b = data["devices"].values()
    assert start_details(a) == ("预约",50.,12.,"")
    assert start_details(b) == ("本机",None,None,"")
    html = capture_summary(data)
    assert "&lt;手机&gt;" in html and "连接中断" in html and "电脑收帧" in html
    assert "120 / 120" in html and "+50.00" in html and "+12.00" in html
    a["meta"]["startRxNs"] += 80_000_000
    assert start_details(a)[1] == -30 and "已过" in start_details(a)[3]
    for attr, name, value in (("meta","targetNs",4),("meta","timeSource","unknown"),
                              ("media","clock_verified",False),("meta","firstNs",0)):
        copy = deepcopy(a)
        copy[attr][name] = value
        assert start_details(copy)[2] is None
    a["events"][0].update(atNs=0,target=0)
    assert start_details(a) == ("立即",None,None,"")
    a["events"].clear()
    assert start_details(a)[0] == "待核对"


def test_dialog_switches_back_to_structured_summary():
    import os
    app = QApplication.instance() or QApplication([])
    from PySide6.QtWidgets import QWidget
    from PySide6.QtGui import QFontDatabase
    if os.getenv("ML_CAPTURE_RENDER"):
        from pose2sim_pipeline_gui.lab_ui import style
        for font in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+font)
        style(app)
    page = QWidget()
    page.host = SimpleNamespace(need=lambda: object())
    page.store = SimpleNamespace(evidence=lambda *args: None)
    page.record = sample()
    seen = []
    def inspect():
        dialog = QApplication.activeModalWidget()
        try:
            summary = dialog.findChild(ReportView)
            details = dialog.findChild(QPlainTextEdit)
            button = next(b for b in dialog.findChildren(QPushButton) if b.text()=="原片明细")
            if dest := os.getenv("ML_CAPTURE_RENDER"):
                dialog.grab().save(dest)
            seen.append(summary.isVisible() and "120 / 120" in summary.toPlainText())
            button.click()
            seen.append(details.isVisible() and "拍摄编号" in details.toPlainText())
            button.click()
            seen.append(summary.isVisible())
        finally:
            dialog.close()
    QTimer.singleShot(150, inspect)
    CapturePage.report(page)
    page.close()
    assert seen == [True,True,True]

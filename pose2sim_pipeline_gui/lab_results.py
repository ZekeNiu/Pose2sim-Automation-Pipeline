"""OpenSim result inspector and optional, model-gated ForcePose controls."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QSlider, QWidget, QVBoxLayout
from .lab_ui import box, col, label, btn, note, combo, line, form, edit, scroll
from .lab_canvas import Trace
from .joint_metadata import metadata_for, ordered_columns, is_supported_joint_column
from .mot import read_mot
from .forcepose_bridge import ForcePoseSettings, latest_result, result_is_current, run_forcepose, trial_videos
from .forcepose_runtime import ForcePoseProcess, check_forcepose_environment, install_forcepose, WEIGHTS_PATH
from .forcepose_report import export_opensim_bundle
from .lab_forms import numbers, scalar
from .lab_studio import number, angular_velocity


def marker_quality(path: Path, times):
    """Only display an unnamed OpenSim diagnostic if it unambiguously fits this motion."""
    files = list(path.parent.glob("*_ik_marker_errors.sto"))
    candidates = [p for p in files if p.name == path.stem + "_ik_marker_errors.sto"]
    if not candidates and len(list(path.parent.glob("*.mot"))) == 1:
        candidates = files
    if len(candidates) != 1:
        return ""
    try:
        frame = read_mot(candidates[0]).frame
        if (
            len(frame) != len(times)
            or not len(times)
            or not np.allclose(frame["time"], times, rtol=0, atol=1.0e-5)
        ):
            return ""
        rms = frame["marker_error_RMS"].to_numpy(float)
        peak = frame["marker_error_max"].to_numpy(float)
        if not np.isfinite([rms, peak]).all() or min(rms.min(), peak.min()) < 0:
            return ""
        return f"标记点拟合误差　平均 RMS  {100 * rms.mean():.2f} cm　最大  {100 * peak.max():.2f} cm"
    except (ValueError, KeyError, OSError):
        return ""


class Results(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.motion = combo([])
        self.joint = combo([])
        self.metric = combo([("关节角度", "angle"), ("关节角速度", "speed")])
        self.stat = label("—", "metric")
        self.unit = label("°", "unit")
        self.extrema = label("", "status")
        self.defn = note("")
        self.quality = label("", "status")
        self.quality.setToolTip(
            "逆运动学拟合中模型标记点与输入轨迹的距离。不能据此推断关节角或空间位置的真实误差。"
        )
        self.cursor = label("", "number")
        self.trace = Trace()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.scrub)
        self.motion.currentIndexChanged.connect(self.read)
        self.joint.currentIndexChanged.connect(self.update_chart)
        self.metric.currentIndexChanged.connect(self.update_chart)
        self.data = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box((self.motion, 3), (self.joint, 2), (self.metric, 2)))
        layout.addWidget(box(self.stat, self.unit, None, self.extrema, 14, self.cursor))
        layout.addWidget(self.trace, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.quality)
        layout.addWidget(self.defn)
        layout.addWidget(line())
        layout.addWidget(
            box(
                btn("回看 OpenSim", lambda: host.preview("osim"), "play"),
                None,
                btn("Excel", lambda: host.open_report(".xlsx"), "open"),
                btn("完整报告", lambda: host.open_report(".html"), "open", True),
            )
        )

    def refresh(self, trial):
        self.motion.clear()
        self.motion.setPlaceholderText("尚未生成 OpenSim 运动文件")
        for path in sorted((trial / "kinematics").glob("*.mot")):
            self.motion.addItem(path.stem, str(path))
        if self.motion.count():
            self.motion.setCurrentIndex(0)
        else:
            self.read()

    def read(self):
        self.data = None
        self.quality.clear()
        self.quality.hide()
        self.joint.clear()
        if not self.motion.currentData():
            self.update_chart()
            return
        try:
            self.data = read_mot(Path(self.motion.currentData()))
            if "time" not in self.data.frame:
                raise ValueError("运动文件缺少 time 时间列。")
            text = marker_quality(self.data.path, self.data.frame["time"].to_numpy(float))
            self.quality.setText(text)
            self.quality.setVisible(bool(text))
        except (ValueError, OSError, KeyError) as exc:
            self.update_chart()
            self.defn.setText(f"无法读取所选运动文件。{exc}")
            return
        self.joint.blockSignals(True)
        for key in ordered_columns([k for k in self.data.frame if is_supported_joint_column(k)]):
            self.joint.addItem(metadata_for(key).zh, key)
        self.joint.setCurrentIndex(max(0, self.joint.findData("knee_angle_r")))
        self.joint.blockSignals(False)
        self.update_chart()

    def update_chart(self):
        self.trace.samples = []
        self.trace.cursor = None
        self.trace.update()
        self.stat.setText("—")
        self.defn.setText("完成离线分析后，选择运动文件查看结果。")
        self.extrema.clear()
        self.cursor.clear()
        key = self.joint.currentData()
        if self.data is None or not key:
            return
        t = self.data.frame.time.to_numpy(float)
        v = self.data.frame[key].to_numpy(float)
        if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
            self.defn.setText("时间列无效，无法计算角速度。")
            return
        if not self.data.in_degrees:
            v = np.rad2deg(v)
        speed = self.metric.currentData() == "speed"
        if speed:
            v = angular_velocity(v, t)
        self.unit.setText("°/s" if speed else "°")
        self.trace.samples = list(zip(t, v))
        if np.isfinite(v).any():
            msg = f"最小值　{np.nanmin(v):.1f}　　 最大值　{np.nanmax(v):.1f}"
            if not speed:
                msg += f"　　 活动范围　{np.nanmax(v) - np.nanmin(v):.1f}°"
            self.extrema.setText(msg)
        self.defn.setText(
            "OpenSim 逆运动学　·　"
            + ("按运动文件时间列求导，方向沿用模型坐标。" if speed else metadata_for(key).direction)
        )
        self.slider.setRange(0, len(t) - 1)
        self.slider.setValue(0)
        self.scrub(0)

    def scrub(self, i):
        if i < len(self.trace.samples):
            t, v = self.trace.samples[i]
            self.trace.cursor = t
            self.trace.update()
            self.stat.setText(number(v))
            self.cursor.setText(f"{t:.3f} s")


class ForceControls:
    def __init__(self, host):
        self.host = host
        self.camera = combo([])
        self.mass = edit("", "请填写本次实际体重")
        self.start = edit("", "开始时间")
        self.end = edit("", "结束时间")
        self.status = note("")
        self.runbtn = btn("开始受力估算", self.run, "play", True)
        self.runbtn.setEnabled(False)
        self.widget = scroll(
            col(
                label("ForcePose　·　单人受力估算", "heading"),
                note("基于单个机位的二维姿态预测。结果未经测力台验证，不能直接作为 OpenSim 逆动力学载荷。"),
                self.status,
                box(
                    btn("检查组件", self.probe),
                    btn("导入官方模型", self.install),
                    btn("安装或修复", lambda: self.install(False)),
                    None,
                ),
                line(),
                form(
                    ("视频机位", self.camera),
                    ("实测体重 · kg", self.mass),
                    ("范围 · s", box(self.start, self.end)),
                ),
                box(self.runbtn, btn("查看结果", self.show), btn("导出 OpenSim 数据包", self.export), None),
                None,
                gap=18,
                margins=(0, 8, 18, 0),
            )
        )
        self.status.setText(
            "请检查组件和模型。" if WEIGHTS_PATH.is_file() else "尚缺可信的官方模型。导入并通过加载检查后可用。"
        )

    def refresh(self, trial):
        self.trial = trial
        self.camera.clear()
        self.mass.clear()
        self.start.clear()
        self.end.clear()
        for p in trial_videos(trial):
            self.camera.addItem(p.name, p.name)

    def settings(self):
        a, b = numbers(self.start.text()), numbers(self.end.text())
        if len(a) > 1 or len(b) > 1:
            raise ValueError("每个时间框仅填一个数。")
        item = ForcePoseSettings(
            self.camera.currentData() or "", scalar(self.mass), a[0] if a else None, b[0] if b else None
        )
        item.validate()
        return item

    def checked(self, status):
        self.status.setText(status.message)
        self.runbtn.setEnabled(status.ready)

    def probe(self):
        self.host.run_task(lambda log: check_forcepose_environment(), self.checked)

    def install(self, local=True):
        from pathlib import Path

        name = (
            QFileDialog.getOpenFileName(self.host, "选择可信的官方权重", "", "权重 (*.bin *.tar.gz)")[0]
            if local
            else ""
        )
        if local and not name:
            return
        job = ForcePoseProcess()

        def prepare(log):
            install_forcepose(job, log, Path(name) if name else None)
            return check_forcepose_environment()

        self.host.run_task(prepare, self.checked, cancel=job.cancel)

    def run(self):
        settings = self.settings()
        job = ForcePoseProcess()
        self.host.run_task(
            lambda log: run_forcepose(self.trial, settings, job, log),
            lambda r: self.host.open_path(r.report_path),
            cancel=job.cancel,
        )

    def result(self):
        item = self.settings()
        r = latest_result(self.trial, item.camera)
        if not r or not result_is_current(self.trial, item, r):
            raise ValueError("未找到与本次输入和设置一致的结果，请先完成估算。")
        return item, r

    def show(self):
        self.host.open_path(self.result()[1].report_path)

    def export(self):
        s, r = self.result()
        self.host.run_task(lambda log: export_opensim_bundle(self.trial, r, s), self.host.open_path)

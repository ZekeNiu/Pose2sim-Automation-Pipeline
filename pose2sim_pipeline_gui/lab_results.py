"""OpenSim result inspector and optional, model-gated ForcePose controls."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QSlider, QWidget, QVBoxLayout
from .lab_ui import box, col, label, btn, note, combo, line, form, edit, scroll, help_btn
from .lab_canvas import Trace
from .lab_metrics import angular_velocity, mot_catalog, paired_model
from .mot import read_mot
from .forcepose_bridge import ForcePoseSettings, latest_result, result_is_current, run_forcepose, trial_videos
from .forcepose_runtime import ForcePoseProcess, check_forcepose_environment, install_forcepose, WEIGHTS_PATH
from .forcepose_report import export_opensim_bundle
from .lab_forms import numbers, scalar
from .lab_studio import number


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
        self.measure = combo([("关节角度", "angle"), ("关节角速度", "speed")])
        self.stat = label("—", "metric")
        self.unit = label("°", "unit")
        self.extrema = label("", "status")
        self.defn = note("")
        self.quality = label("", "status")
        self.quality.setToolTip(
            "逆运动学拟合中模型标记点与输入轨迹的距离。不能据此推断关节角或空间位置的真实误差。"
        )
        self.current_time = label("", "number")
        self.trace = Trace()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.scrub)
        self.motion.currentIndexChanged.connect(self.read)
        self.joint.currentIndexChanged.connect(self.update_chart)
        self.measure.currentIndexChanged.connect(self.update_chart)
        self.data = None
        self.axes = {}
        self.preview_btn = btn("回看 OpenSim", lambda: host.preview("osim"), "play")
        self._controls(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box((self.motion, 3), (self.joint, 2), (self.measure, 2)))
        layout.addWidget(box(self.stat, self.unit, None, self.extrema, 14, self.current_time))
        layout.addWidget(self.trace, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.quality)
        layout.addWidget(self.defn)
        layout.addWidget(line())
        layout.addWidget(
            box(
                self.preview_btn,
                None,
                btn("Excel", lambda: host.open_report(".xlsx"), "open"),
                btn("完整报告", lambda: host.open_report(".html"), "open", True),
            )
        )

    def _controls(self, enabled):
        for widget in (self.measure, self.joint, self.slider, self.preview_btn):
            widget.setEnabled(enabled)

    def refresh(self, trial):
        self.motion.blockSignals(True)
        self.motion.clear()
        self.motion.setPlaceholderText("尚未生成 OpenSim 运动文件")
        for path in sorted((trial / "kinematics").glob("*.mot")):
            self.motion.addItem(path.stem, str(path))
        if self.motion.count():
            self.motion.setCurrentIndex(0)
        self.motion.blockSignals(False)
        self.motion.setEnabled(bool(self.motion.count()))
        self.read()

    def read(self):
        self.data = None
        self.axes.clear()
        self._controls(False)
        self.quality.clear()
        self.quality.hide()
        self.joint.clear()
        self.slider.setValue(0)
        self.update_chart()
        if not self.motion.currentData():
            return
        try:
            self.data = read_mot(Path(self.motion.currentData()))
            if "time" not in self.data.frame:
                raise ValueError("运动文件缺少 time 时间列。")
            times = self.data.frame["time"].to_numpy(float)
            if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
                raise ValueError("时间戳必须有限且严格递增。")
            self.axes = {item.coordinate: item for item in mot_catalog(self.data)}
            if not self.axes:
                raise ValueError("未找到可确认的旋转坐标，请核对运动文件和对应模型。")
            text = marker_quality(self.data.path, times)
            self.quality.setText(text)
            self.quality.setVisible(bool(text))
        except (TypeError, ValueError, OSError, KeyError) as exc:
            self.data = None
            self.update_chart()
            self.defn.setText(f"无法读取所选运动文件。{exc}")
            return
        self.joint.blockSignals(True)
        for key, item in self.axes.items():
            self.joint.addItem(item.label, key)
            self.joint.setItemData(self.joint.count() - 1, key, Qt.ToolTipRole)
        self.joint.setCurrentIndex(max(0, self.joint.findData("knee_angle_r")))
        self.joint.blockSignals(False)
        self._controls(True)
        self.preview_btn.setEnabled(paired_model(self.data.path) is not None)
        self.preview_btn.setToolTip(
            "" if self.preview_btn.isEnabled() else "请将同名 .osim 模型放入 kinematics。"
        )
        self.update_chart()

    def update_chart(self):
        self.trace.samples = []
        self.trace.cursor = None
        self.trace.update()
        self.stat.setText("—")
        self.unit.clear()
        self.defn.setText("完成离线分析后，选择运动文件查看结果。")
        self.extrema.clear()
        self.current_time.clear()
        key = self.joint.currentData()
        if self.data is None or key not in self.axes:
            return
        t = self.data.frame.time.to_numpy(float)
        v = self.data.frame[key].to_numpy(float)
        v = np.where(np.isfinite(v), v, np.nan)
        if not self.data.in_degrees:
            v = np.rad2deg(v)
        speed = self.measure.currentData() == "speed"
        if speed:
            v = angular_velocity(v, t)
        self.unit.setText("°/s" if speed else "°")
        self.trace.samples = list(zip(t, v))
        if np.isfinite(v).any():
            msg = f"最小值　{np.nanmin(v):.1f}　　 最大值　{np.nanmax(v):.1f}"
            if not speed and not (np.abs(np.diff(v[np.isfinite(v)])) > 180).any():
                msg += f"　　 活动范围　{np.nanmax(v) - np.nanmin(v):.1f}°"
            self.extrema.setText(msg)
        detail = self.axes[key].detail
        if speed:
            detail = "正角速度表示坐标增加，负角速度表示坐标减小。"
            if self.axes[key].constrained:
                detail += "此量受模型约束。"
        self.defn.setText(f"{key}　·　{detail}")
        self.slider.setRange(0, len(t) - 1)
        self.scrub(self.slider.value())

    def scrub(self, i):
        if i < len(self.trace.samples):
            t, v = self.trace.samples[i]
            self.trace.cursor = t
            self.trace.update()
            self.stat.setText(number(v))
            self.current_time.setText(f"{t:.3f} s")


class ForceControls:
    def __init__(self, host):
        self.host = host
        self.camera = combo([])
        self.mass = edit("", "请填写本次实际体重")
        self.start = edit("", "开始时间")
        self.end = edit("", "结束时间")
        self.status = note("")
        self.runbtn = btn("开始受力估算", self.run, "play", True)
        self.ready = False
        self.trial = None
        self.showbtn = btn("查看结果", self.show)
        self.exportbtn = btn("导出 OpenSim 数据包", self.export)
        self.camera.currentIndexChanged.connect(self.update_actions)
        for field in (self.mass, self.start, self.end):
            field.textChanged.connect(self.update_actions)
        self.update_actions()
        self.runbtn.setEnabled(False)
        self.widget = scroll(
            col(
                box(
                    label("ForcePose　·　单人受力估算", "heading"),
                    help_btn(
                        host,
                        "估算受力",
                        "先检查组件与官方权重，再选择能看清全身的单人录像，填写实测体重。时间范围留空会使用完整有效片段。\n\n查看或导出时，机位、体重、时间范围和源文件需与上一次估算一致。导出包仍需核对坐标方向、受力位置及与动作的时间对齐。",
                    ),
                    None,
                ),
                note("受力为单机视频估计值，未经测力台验证。请勿直接用作逆动力学载荷。"),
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
                box(self.runbtn, self.showbtn, self.exportbtn, None),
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
        self.ready = status.ready
        self.update_actions()

    def update_actions(self):
        item = None
        try:
            item = self.settings()
            reason = ""
        except ValueError as error:
            reason = str(error)
        self.runbtn.setEnabled(self.ready and item is not None)
        self.runbtn.setToolTip(reason if self.ready else "请先检查组件和官方模型")
        has_result = bool(item and self.trial and latest_result(self.trial, item.camera))
        for button in (self.showbtn, self.exportbtn):
            button.setEnabled(has_result)
            button.setToolTip("" if has_result else reason or "请先完成一次估算")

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

        def finished(result):
            self.update_actions()
            self.host.open_path(result.report_path)

        self.host.run_task(
            lambda log: run_forcepose(self.trial, settings, job, log),
            finished,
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

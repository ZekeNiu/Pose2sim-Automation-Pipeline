"""Single live monitor for both the project workflow and quick observation."""

from __future__ import annotations

from collections import deque
import json
import math
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import QDialog, QMenu, QSplitter, QStackedWidget, QVBoxLayout, QSizePolicy

from . import realtime_controls
from .lab_capture import device_name, mode_text, pair_dialog, parameters
from .lab_ui import box, col, btn, check, combo, confirm, label, line, note, prompt
from .realtime_records import records
from .realtime_session import Session
from .realtime_views import MetricPanel, Picture, Skeleton
from .workspace import ProjectWorkspace, list_projects


def fps(times):
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0


def phone_capabilities(status, legacy_frame=False):
    """Use live capabilities. Old builds did not announce an app version."""
    version = str(status.get("appVersion") or "未回报")
    if status.get("previewProtocol") == 2 and status.get("remote") is True:
        return version, "独立视频传输", ""
    if status.get("remote") is True and ("previewSent" in status or "previewEncoderSkips" in status):
        return version, "支持独立视频传输，缺少分段统计", ""
    if legacy_frame:
        return version, "兼容预览", "手机正在使用低帧率预览。请先回收原片，再覆盖升级手机应用。"
    return version, "等待手机回报", ""


def open_review(parent, workspace):
    from .realtime_review import ReviewDialog
    from .inline_panel import present_inline

    if not workspace or not (sessions := records(workspace.project_dir)):
        raise ValueError("该项目没有实时运动数据。")
    def show(panel):
        if hasattr(parent, "present_project_panel"):
            parent.present_project_panel(panel, panel.finished)
        else:
            present_inline(parent.body, panel)

    def review(path):
        dialog = ReviewDialog(parent, path)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        show(dialog)

    if len(sessions) > 1:
        dlg, layout = prompt(parent, "选择运动记录", 490)
        pick = combo([(p.parent.name, p) for p in sessions])
        layout.addWidget(pick)
        layout.addWidget(box(None, btn("取消", dlg.reject), btn("回看", dlg.accept, primary=True)))
        show(dlg)
        dlg.accepted.connect(lambda: review(pick.currentData()))
    else:
        review(sessions[0])


class Monitor(QDialog):
    def __init__(self, host):
        super().__init__(host, Qt.Window)
        self.host = host
        self.setWindowTitle("实时监控 · MotionLab")
        self.embedded = False
        self.quick = False
        self.project_context = None
        self.background_error = ""
        self.destination_panel = None
        self.return_from_fullscreen = False
        self.window_size = None
        self.manual_order = self.allow_auto = False
        self.resize(1340, 850)
        self.setMinimumSize(940, 610)
        self.session = Session(host)
        self.mobile = host.mobile
        self.control = self.session.ctl
        self.tiles = {}
        self.focused = ""
        self.concealed = set()
        self.layers = dict(
            image=True, bones=True, dots=True, names=False, scores=False, trails=False, angles=False
        )
        self.desired = {}
        self.last_result = self.last_poll = 0.0
        self.last_space = None
        self.deferred = False
        self.cal_dialog = None
        self.time_dialog = None
        self.samples = deque(maxlen=150)
        self.costs = deque(maxlen=150)
        self.gaps = {}
        self.layout_key = ""
        self.placement = None
        self.plot_location = host.prefs.value("realtime/plotLocation", "auto")
        self.side_values = host.prefs.value("realtime/sideValues", True, type=bool)
        self.panel = None
        self.add_phone = btn("连接手机", lambda: self.run(self.pair), "add", True)
        self.add_pc = btn("其他摄像头", lambda: self.run(self.connect_local), "cam")
        self.add_pc.setToolTip("接入电脑摄像头、USB 摄像头或网络视频流")
        self.add_device = btn("添加设备", self.devices_menu, "add")
        self.pop_out = btn("", lambda: self.present(False), "open", kind="flat")
        self.pop_out.setAccessibleName("独立窗口")
        self.pop_out.setToolTip("在独立窗口打开")
        self.assign = btn("机位与回收", self.mobile.show_organizer, kind="flat")
        self.options = btn("更多", self.more, kind="flat")
        self.preview = check("画面", True)
        self.bones = btn("骨架", None, kind="tab")
        self.three = btn("三维视图", None, kind="tab")
        self.three.setToolTip("单机估计无需标定。多机重建需先确认标定与时间。")
        self.metrics = btn("指标", None, kind="tab")
        for toggle in (self.bones, self.metrics, self.three):
            toggle.setCheckable(True)
        self.bones.setToolTip("在画面上叠加骨架")
        self.metrics.setToolTip("选择运动指标，查看读数或曲线")
        self.mode = combo([("自动分析", "auto"), ("二维投影", "2d"), ("单机三维估计", "mono")])
        self.mode.setAccessibleName("分析方式")
        self.mode.setToolTip("自动模式仅在空间标定、时间对应和人体观测均通过检查时使用多目三维。")
        self.mode.setFixedWidth(142)
        self.quality = combo([("快速", "fast"), ("均衡", "balanced"), ("高精度", "accurate")])
        self.quality.setCurrentIndex(1)
        self.quality.setFixedWidth(103)
        self.calibrate = btn("空间标定", lambda: self.run(self.calibration), "cal", kind="flat")
        self.full = btn("全屏", self.fullscreen, kind="flat")
        self.views_btn = btn("布局", self.layout_options, kind="flat")
        intro = label("选择采集设备", "title")
        intro.setAlignment(Qt.AlignCenter)
        self.empty = col(
            None,
            intro,
            box(
                None,
                self.add_phone,
                self.add_pc,
                None,
            ),
            None,
            gap=15,
            margins=(32, 16, 32, 16),
        )
        self.grid = QSplitter(Qt.Vertical)
        self.grid.setChildrenCollapsible(False)
        self.sticks = Skeleton()
        self.stick_panel = QStackedWidget()
        self.stick_panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.stick_panel.setMinimumWidth(202)
        self.stick_panel.addWidget(self.sticks.panel())
        self.spatial_title = label("多机三维", "heading")
        self.spatial_info = label("", "status", True)
        self.spatial_info.setAlignment(Qt.AlignCenter)
        self.spatial_action = btn("开始标定", lambda: self.run(self.spatial_step), primary=True)
        self.use_single = btn("改用单机估计", self.single_view, kind="flat")
        self.stick_panel.addWidget(col(
            None, box(None, self.spatial_title, None), self.spatial_info, 4,
            box(None, self.spatial_action, None), box(None, self.use_single, None), None,
            gap=7, margins=(10, 8, 10, 8)))
        self.stick_panel.hide()
        from .realtime_readings import Readings
        self.panel = MetricPanel()
        self.panel.configure(host.prefs)
        self.panel.use_readings()
        self.panel.hide()
        self.numbers = Readings(self.panel)
        self.numbers.hide()
        self.panel.numbers = self.numbers
        self.video_stage = box((self.grid, 1), (self.numbers, 1), gap=16)
        self.video_stage.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.wall = QSplitter(Qt.Horizontal)
        self.wall.setChildrenCollapsible(False)
        self.video_shell = box((self.video_stage, 1), gap=0)
        self.wall.addWidget(self.video_shell)
        self.wall.addWidget(self.stick_panel)
        self.wall.setStretchFactor(0, 3)
        self.wall.setStretchFactor(1, 2)
        self.body = QSplitter(Qt.Vertical)
        self.body.setChildrenCollapsible(False)
        self.body.addWidget(self.wall)
        self.body.addWidget(self.panel)
        self.body.setSizes([500, 205])
        self.body.splitterMoved.connect(self.remember_split)
        self.state = label("", "status")
        self.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.issue = label("", "muted")
        self.issue.setStyleSheet("color:#91451e")
        self.issue.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.record_options = btn("录制", self.toggle_recording, "cam")
        self.saving_options = False
        self.save_video, self.save_data = check("原片"), check("运动数据")
        self.target = btn("实时监控文件夹", self.destination, kind="flat")
        self.review = btn("回看", lambda: self.run(self.review_last), kind="flat")
        self.cancel = btn("取消准备", lambda: self.run(self.cancel_preparation))
        self.act = btn("准备录像", lambda: self.run(self.action), primary=True)
        self.resolve = btn("核实停录", self.mobile.resolve_stops)
        self.elapsed = label("", "number")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        self.tools = box(self.bones, self.metrics, self.three, gap=2, margins=(3, 3, 3, 3), name="tabs")
        self.toolbar = box(
            self.add_device, self.tools, self.mode, None, self.assign, self.calibrate,
            self.views_btn, self.pop_out, self.full, self.options, gap=6,
        )
        self.actions = box(
            self.save_video, self.save_data, self.target, (self.state, 1), self.elapsed,
            self.review, self.resolve, self.cancel, self.record_options, self.act, gap=8,
        )
        self.bottom_rule = line()
        self.sheet = col(
                self.toolbar,
                (self.empty, 1),
                (self.body, 1),
                self.issue,
                self.bottom_rule,
                self.actions,
                margins=(20, 16, 20, 16),
                gap=9,
                name="sheet",
        )
        layout.addWidget(self.sheet)
        for button in self.findChildren(type(self.act)):
            button.setAutoDefault(False)
        self.shortcut = QShortcut(QKeySequence("F11"), self, activated=self.fullscreen)
        self.shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.preview.setParent(self)
        self.preview.hide()
        self.quality.setParent(self)
        self.quality.hide()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.setInterval(12)
        self.signature = None
        self.rows = []
        for flag in (self.preview, self.bones, self.three, self.metrics):
            flag.toggled.connect(self.switch)
        self.mode.currentIndexChanged.connect(self.reconfigure)
        self.quality.currentIndexChanged.connect(self.reconfigure)
        self.save_data.toggled.connect(self.update_actions)
        self.save_video.toggled.connect(self.update_actions)
        self.refresh()

    def run(self, fn):
        self.session.error = ""
        try:
            fn()
        except Exception as exc:
            self.session.error = str(exc) or type(exc).__name__
        self.refresh()

    def present(self, embedded, *, quick=None):
        """Move the one view and session, never open a second camera/worker."""
        page = self.mobile
        was_quick = self.quick
        if quick is not None:
            self.quick = quick
        if embedded and not self.quick:
            self.reconcile_project()
        if self.embedded != embedded or (embedded and was_quick != self.quick):
            if self.isFullScreen():
                self.showNormal()
            if self.embedded:
                (self.host.quick_area.layout() if was_quick else page.surface).removeWidget(self)
            if embedded:
                if not self.embedded:
                    self.window_size = self.size()
                self.setParent(self.host.quick_area if self.quick else page, Qt.Widget)
                self.setMinimumSize(0, 0)
                (self.host.quick_area.layout() if self.quick else page.surface).addWidget(self, 1)
            else:
                self.setParent(self.host, Qt.Window)
                self.setMinimumSize(940, 610)
                if self.window_size:
                    self.resize(self.window_size)
            self.embedded = embedded
        self.host.quick_detached.setVisible(self.quick and not embedded)
        if embedded and not self.quick:
            page.organizer.hide()
            page.detached.hide()
        elif not embedded and page.isVisible():
            page.show_detached()
        self.assign.setVisible(embedded and not self.quick)
        self.pop_out.setVisible(embedded)
        margin = 0 if embedded else 14
        self.layout().setContentsMargins(margin, margin, margin, margin)
        self.sheet.layout().setContentsMargins(*((2, 0, 2, 0) if embedded else (20, 16, 20, 16)))
        self.sheet.layout().setSpacing(7 if embedded else 10)
        self.sheet.setProperty("embedded", embedded)
        self.sheet.update()
        self.show()
        if not embedded:
            self.raise_()
            self.activateWindow()

    def suspend_page(self):
        if not self.embedded or self.isHidden():
            return
        self.panel.cancel_picker()
        if self.destination_panel:
            self.destination_panel.reject()
        if self.time_dialog:
            self.time_dialog.reject()
        if self.cal_dialog:
            self.cal_dialog.close()
        self.hide()
        self.remember_layout()
        s = self.session
        if not s.busy:
            s.release()
            self.arrange()
            self.origin_display()
        elif not s.data:
            s.stop_model()
        self.sync_preview(False)
        self.refresh_bar()

    def reconcile_project(self):
        """Retarget only idle sessions when a detached monitor docks in a different project."""
        s = self.session
        w = self.host.workspace if not self.host.batch else None
        name = w.name if w else None
        if s.busy or self.control.active or name == self.project_context:
            return
        if self.destination_panel:
            self.destination_panel.reject()
        if self.cal_dialog:
            self.cal_dialog.close()
        if self.time_dialog:
            self.time_dialog.reject()
        self.project_context = name
        s.project = w if w and not (self.host.has_recordings or self.mobile.record or records(w.project_dir)) else None
        s.saved = None
        self.desired = dict(self.mobile.assignments) if w else {}
        self.allow_auto = not self.mobile.plan
        if s.views:
            self.manual_order = True
            s.cameras, s.calibration, s.invalid = {}, {}, {}
            s.sync_options.clear()
            s.new_epoch()
            self.origin_display()
            s.notice = "项目已切换，请核对机位和保存位置。"

    def enter(self, project=False, sources=(), with_data=False, *, embedded=False, quick=False):
        s = self.session
        if not s.busy and not s.jobs and not self.isVisible() and not s.views:
            s.error = s.notice = s.take = ""
            s.output = s.saved = s.last_receipt = None
            self.focused = ""
            self.concealed.clear()
            self.manual_order = self.deferred = False
            self.allow_auto = not sources and not (project and self.mobile.plan)
            s.project = self.host.workspace if project and not self.host.batch else None
            self.project_context = s.project.name if s.project else None
            self.desired = {}
            if s.project:
                self.desired = dict(self.mobile.assignments)
                s.configs.update(self.mobile.configs)
                if self.host.has_recordings or self.mobile.record or records(s.project.project_dir):
                    s.project = None
            elif not sources:
                try:
                    order = json.loads(self.host.prefs.value("realtime/order", "[]"))
                    self.desired = dict(enumerate(order, 1))
                except (TypeError, ValueError):
                    self.desired = {}
            self.preview.setChecked(True)
            s.settings["device"] = "cpu" if self.host.cpu_only.isChecked() else "auto"
            self.save_video.setChecked(False)
            self.saving_options = bool(with_data or (sources and self.host.record.isChecked()))
            self.save_data.setChecked(with_data)
            if sources:
                self.save_video.setChecked(self.host.record.isChecked())
                try:
                    from .live import LiveOptions
                    from .lab_forms import numbers

                    offsets = tuple(numbers(self.host.offsets.text())) if self.host.cam_sync.isChecked() else ()
                    LiveOptions(mode="camera", sources=tuple(sources), offsets_s=offsets).validate()
                    for i, src in enumerate(sources, 1):
                        s.attach(src, f"机位 {i}")
                    if self.host.cam_sync.isChecked():
                        s.sync_options = dict(zip(s.views, offsets or [0.0] * len(sources)))
                except Exception:
                    s.release()
                    raise
            self.origin_display()
        if self.background_error:
            s.error, self.background_error = self.background_error, ""
        self.present(embedded, quick=quick)
        if self.control and self.control.link.devices():
            self.control.link.open()
        self.timer.setInterval(12)
        self.timer.start()
        self.refresh()

    def origin_display(self):
        self.panel.clear()
        self.last_space = None
        for tile in self.tiles.values():
            tile.image.show_frame(None)
        self.samples.clear()
        self.costs.clear()
        self.last_result = 0.0
        self.sticks.center = None
        self.sticks.points = {}
        self.sticks.update()

    def toggle_recording(self):
        self.saving_options = not self.saving_options
        if self.saving_options and not (self.save_video.isChecked() or self.save_data.isChecked()):
            self.save_video.setChecked(True)
        self.update_actions()

    def destination(self):
        s = self.session
        if self.destination_panel:
            return
        dlg, layout = prompt(self, "保存到项目", 502)
        self.destination_panel = dlg
        dlg.finished.connect(lambda *_: setattr(self, "destination_panel", None))
        target = combo([("实时监控文件夹（新试次）", "")] + [(name, name) for name in list_projects()])
        if s.project:
            target.setCurrentIndex(max(0, target.findData(s.project.name)))
        layout.addWidget(target)
        layout.addWidget(box(None, btn("取消", dlg.reject), btn("选择", dlg.accept, primary=True)))
        def selected():
            if s.busy or self.control.active:
                return
            s.project = ProjectWorkspace(target.currentData()) if target.currentData() else None
            self.refresh()
        dlg.accepted.connect(selected)
        from .inline_panel import present_inline
        present_inline(self.body, dlg)

    def connect_local(self):
        if options := realtime_controls.camera_selector(self):
            self.session.attach(*options)

    def devices_menu(self):
        menu = QMenu(self)
        menu.addAction("连接手机", self.add_phone.click)
        menu.addAction("电脑摄像头、USB 或 RTSP", self.add_pc.click)
        peers = self.control.link.devices()
        current = {v.device for v in self.session.views.values()}
        for d in peers:
            if d not in current and self.control.phone(d).online:
                menu.addAction("添加 " + device_name(peers, d),
                               lambda checked=False, k=d: self.run(lambda: self.session.add(k, device_name(peers, k))))
        menu.exec(self.add_device.mapToGlobal(self.add_device.rect().bottomLeft()))

    def pair(self):
        # With a specific project or local sources, only add a newly paired phone by default.
        known = set(self.control.link.devices())
        pair_dialog(self)
        for d in self.control.link.devices().keys() - known:
            if d not in self.desired.values():
                self.desired[max(self.desired, default=0) + 1] = d

    def reconfigure(self):
        self.deferred = False
        s = self.session
        s.settings = dict(
            mode=self.mode.currentData(),
            quality=self.quality.currentData(),
            device="cpu" if self.host.cpu_only.isChecked() else "auto",
        )
        s.new_epoch()
        self.origin_display()
        self.panel.cancel_picker()
        if self.mode.currentData() == "mono":
            self.three.setChecked(True)
        elif self.mode.currentData() == "2d":
            self.three.setChecked(False)

    def switch(self):
        self.deferred = False
        if self.sender() is self.three and self.three.isChecked() and not self.session.busy:
            if len(self.session.views) == 1:
                self.single_view()
            elif self.mode.currentData() == "2d":
                self.mode.setCurrentIndex(self.mode.findData("auto"))
        if self.sender() is self.metrics:
            self.panel.clear()
        for tile in self.tiles.values():
            tile.image.show_frame(None)
        self.refresh()

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            if self.return_from_fullscreen and (self.mobile.isVisible() or self.host.quick_active):
                self.present(True)
            self.return_from_fullscreen = False
        else:
            self.return_from_fullscreen = self.embedded
            if self.embedded:
                self.present(False)
            self.showFullScreen()
        self.full.setText("退出全屏" if self.isFullScreen() else "全屏")

    def reject(self):
        if self.isFullScreen():
            self.fullscreen()
        elif not self.embedded:
            self.close()

    def closeEvent(self, event):
        self.return_from_fullscreen = False
        self.full.setText("全屏")
        if self.host.quick_active and not self.embedded:
            event.ignore()
            self.present(True, quick=True)
            self.refresh()
            return
        if self.mobile.isVisible() and self.mobile.detached.isVisible():
            event.ignore()
            self.present(True, quick=False)
            self.refresh()
            return
        self.remember_layout()
        if self.cal_dialog:
            self.cal_dialog.close()
        if self.time_dialog:
            self.time_dialog.reject()
        s = self.session
        if s.views:
            self.host.prefs.setValue(
                "realtime/order", json.dumps([v.device for v in s.views.values() if not v.camera])
            )
        if not s.busy:
            s.release()
            self.focused = ""
            self.concealed.clear()
            self.arrange()
            self.origin_display()
        elif s.armed:
            s.stop()
            s.release()
            self.arrange()
        elif not s.data:
            s.stop_model()
        self.sync_preview(False)
        self.refresh_bar()
        event.accept()

    def sync_preview(self, visible=True):
        if self.control is None:
            return
        need = (visible and (self.needs_model() or self.preview.isChecked())) or (
            self.session.recording and self.session.data
        )
        page_live = (
            self.mobile.organizer.isVisible()
            and self.mobile.preview.isChecked()
            and (self.control.active or not self.mobile.locked())
        )
        self.control.preview_enabled(bool(need or page_live))

    def needs_model(self):
        return bool(
            (self.session.recording and self.session.data)
            or self.isVisible()
            and (self.bones.isChecked() or self.metrics.isChecked() or self.three.isChecked())
        )

    def refresh_bar(self):
        s = self.session
        bar = self.host.live_bar
        bar.setVisible(s.busy and not (self.embedded and self.isVisible()))
        if s.busy:
            self.host.live_stop.setText("取消准备" if s.armed else "结束全部录像" if s.raw else "结束保存")
            self.host.live_notice.setText(self.state.text())
            self.host.live_notice.setToolTip(s.output.name)

    def shutdown(self):
        self.timer.stop()
        if self.cal_dialog:
            self.cal_dialog.close()
        self.session.shutdown()

    def single_view(self):
        if not self.session.busy:
            self.mode.setCurrentIndex(self.mode.findData("mono"))
            self.three.setChecked(True)

    def spatial_step(self):
        if self.spatial_action.property("timing"):
            self.alignment()
        else:
            self.calibration()

    def spatial_status(self):
        s = self.session
        mode = s.settings["mode"]
        self.three.setEnabled(not (s.busy and mode == "2d"))
        self.panel.intended_space = "mono" if mode == "mono" else "2d"
        if not self.three.isChecked():
            return
        usable = [k for k in s.views if k in s.cameras and k not in s.invalid]
        comparable = [k for k in usable if (k in s.sync_options if s.views[k].camera else
                      s.views[k].frame is not None and s.views[k].frame.margin <= .010)]
        timing = (len(usable) >= 2 and len(comparable) < 2
                  and any(s.views[k].camera and k not in s.sync_options for k in usable))
        waiting = len(usable) >= 2 and len(comparable) < 2 and not timing
        needs_step = mode != "mono" and len(comparable) < 2
        self.stick_panel.setCurrentIndex(int(needs_step))
        if not needs_step:
            return
        single = len(s.views) < 2
        self.spatial_title.setText("单机三维估计" if single else "多机三维重建")
        self.spatial_info.setText(
            "单个机位无需标定。" if single else
            "等待相机校时。请保持设备连接。" if waiting else
            "电脑摄像头记录收帧时间，请先核对机位时差。" if timing else
            "机位或镜头已变化，请复核标定。" if s.invalid else
            "让各机位同时拍到受试者，再核对相机位置。")
        self.spatial_action.setProperty("timing", timing)
        self.spatial_action.setText("核对时间" if timing else "空间标定")
        self.spatial_action.setVisible(not single and not waiting and not (timing and s.busy))
        self.use_single.setVisible(not s.busy)
        self.use_single.setText("使用单机估计" if single else "改用单机估计")

    def calibration(self):
        from .realtime_calibration import CalibrationDialog

        s = self.session
        if self.cal_dialog:
            self.cal_dialog.show()
            self.cal_dialog.raise_()
            return
        self.panel.cancel_picker()
        if self.time_dialog:
            self.time_dialog.reject()
        dlg = CalibrationDialog(
            self,
            s.project.project_dir if s.project else None,
            s.snapshot,
            self.apply_calibration,
        )
        dlg.motion_snapshot = lambda: s.snapshot(analyzed=True)
        dlg.set_context(lambda: dict(mode=s.settings["mode"], names=list(s.views), busy=s.busy, recording=s.recording,
                                     local=any(v.camera is not None for v in s.views.values()),
                                     bones=self.bones.isChecked()))
        dlg.monoRequested.connect(self.single_view)
        dlg.timingRequested.connect(lambda: self.run(self.alignment))
        if s.cameras:
            dlg.set_active(s.cameras, s.calibration)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda *_: setattr(self, "cal_dialog", None))
        self.cal_dialog = dlg
        from .inline_panel import present_inline
        present_inline(self.body, dlg)

    def apply_calibration(self, cameras, meta):
        s = self.session
        if s.measure:
            from .capture_store import _save
            from .realtime_records import clean

            _save(
                s.measure.root / f"calibration_{time.time_ns()}.json",
                clean(dict(meta, effective_s=time.perf_counter() - s.measure.origin, enabled=bool(cameras))),
            )
        if s.recording and s.geometry_log:
            s.geometry_log.changed()
        s.cameras, s.calibration = cameras, meta
        s.new_epoch()
        self.origin_display()
        self.sticks.show_ground = bool(meta.get("floor"))
        self.sticks.axes = bool(meta.get("vertical"))
        if cameras and self.three.isChecked() and not s.busy:
            self.mode.setCurrentIndex(self.mode.findData("auto"))

    def cancel_preparation(self):
        s = self.session
        if s.armed:
            s.stop()
            if not self.isVisible():
                s.release()
                self.arrange()
                self.origin_display()
                self.sync_preview(False)

    def action(self):
        s = self.session
        if s.recording:
            s.stop()
            self.saving_options = False
            s.project = None
            if not self.isVisible():
                s.release()
                self.arrange()
        elif s.armed and not self.isVisible():
            s.stop()
            s.release()
        elif self.control.started:
            self.control.stop()
        elif s.armed:
            s.begin()
            self.origin_display()
        else:
            if self.embedded and not self.quick:
                self.reconcile_project()
            if self.cal_dialog:
                self.cal_dialog.close()
            self.deferred = False
            if s.project and any(
                self.desired.get(i) and self.desired.get(i) != v.device for i, v in enumerate(s.views.values(), 1)
            ):
                if not confirm(
                    self,
                    "机位分配有变动",
                    "当前设备顺序与项目上次分配不同。请先核对机位与标定。",
                    "按当前顺序保存",
                ):
                    return
            s.prepare(self.save_video.isChecked(), self.save_data.isChecked(), s.project)
            self.host.schedule_sync()
            if not s.raw:
                s.begin()
                self.origin_display()
        # Do not let a double click immediately stop a new recording.
        self.act.setEnabled(False)
        self.deadline = time.monotonic() + 0.38

    def update_actions(self, *_):
        s = self.session
        busy = s.busy or bool(self.control.active)
        if not busy and self.embedded and not self.quick and self.isVisible():
            self.reconcile_project()
        for button in (self.add_pc, self.add_phone, self.add_device, self.save_video, self.save_data, self.target):
            button.setEnabled(not busy)
        self.assign.setEnabled(not s.busy)
        choosing = self.saving_options and not busy
        self.record_options.setVisible(not busy and bool(s.views))
        self.record_options.setText("取消" if choosing else "录制")
        self.save_video.setVisible(choosing)
        self.save_data.setVisible(choosing)
        self.mode.setEnabled(not s.busy)
        self.quality.setEnabled(not s.busy)
        self.target.setVisible(choosing)
        dest = s.project.name if s.project else "实时监控文件夹"
        self.target.setText(self.target.fontMetrics().elidedText(dest, Qt.ElideRight, 145))
        self.target.setToolTip(dest)
        self.resolve.setVisible(
            any(self.control.needs_confirmation(d) for d in self.control.active.get("cameras", {}))
        )
        self.cancel.setVisible(s.armed)
        self.elapsed.setVisible(s.recording)
        if s.recording:
            elapsed = int(time.perf_counter() - s.origin)
            self.elapsed.setText(f"{elapsed // 60:02d}:{elapsed % 60:02d}")
            self.elapsed.setStyleSheet("color:#a93428")
        ready = True
        if s.recording:
            action = "结束全部录像" if s.raw else "结束保存"
        elif self.control.started:
            action = "再次请求停止" if self.control.active["stop"] else "结束全部录像"
        elif s.armed:
            action = "开始全部录像"
            ready = all(self.control.ready(d) for d in s.phones)
        else:
            action = "准备录像" if self.save_video.isChecked() else "开始保存数据"
            ready = bool(s.views) and not self.control.active
        self.act.setVisible(busy or choosing)
        if not busy:
            ready = ready and (self.save_video.isChecked() or self.save_data.isChecked())
        self.act.setText(action)
        self.act.setEnabled(ready and time.monotonic() >= getattr(self, "deadline", 0))
        self.review.setVisible(not busy and bool(s.saved or (s.project and self.mobile.record)))
        self.calibrate.setEnabled(bool(s.views))

    def review_last(self):
        s = self.session
        w = s.saved or s.project
        if w and records(w.project_dir):
            open_review(self, w)
        elif w:
            self.host.choose_name(w.name)
            from .lab_trial_view import Page

            self.host.go(Page.VIDEO)
            self.close()

    def check_times(self):
        from .realtime_alignment import AlignmentDialog

        dialog = AlignmentDialog(self, self.session.saved or self.session.project)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        from .inline_panel import present_inline
        present_inline(self.body, dialog)

    def more(self):
        menu = QMenu(self)
        s = self.session
        if s.views and self.views_btn.isHidden():
            menu.addAction("画面布局", self.layout_options)
        if s.views and self.calibrate.isHidden():
            menu.addAction("空间标定", lambda: self.run(self.calibration))
        menu.addAction("设备管理", self.mobile.devices).setEnabled(not self.control.active)
        if self.embedded and not self.quick:
            menu.addAction("批量接入电脑相机与 RTSP", lambda: self.host.video_mode(1)).setEnabled(not s.busy)
        quality = menu.addMenu("识别精度")
        quality.setEnabled(self.quality.isEnabled())
        for index in range(self.quality.count()):
            entry = quality.addAction(self.quality.itemText(index))
            entry.setCheckable(True)
            entry.setChecked(index == self.quality.currentIndex())
            entry.triggered.connect(lambda checked=False, i=index: self.quality.setCurrentIndex(i))
        menu.addSeparator()
        menu.addAction("同步测试", self.mobile.target)
        if not s.busy and (s.saved or s.project):
            menu.addAction("视频同步", lambda: self.run(self.check_times))
        if not s.busy and any(v.camera for v in s.views.values()):
            menu.addAction("电脑机位时间偏移", lambda: self.run(self.alignment))
        menu.addSeparator()
        menu.addAction("连接与性能详情", self.details)
        if s.saved or s.project:
            menu.addAction("查看上次运动数据", lambda: self.run(self.review_last))
        if not self.embedded:
            menu.addAction("关闭独立窗口", self.close)
        menu.exec(self.options.mapToGlobal(self.options.rect().bottomLeft()))

    def alignment(self):
        from PySide6.QtWidgets import QDoubleSpinBox
        from .lab_ui import form

        s = self.session
        if s.busy or self.time_dialog:
            return
        from .inline_panel import present_inline
        self.panel.cancel_picker()
        dialog = self.time_dialog = QDialog(self)
        layout = QVBoxLayout(dialog)
        layout.addWidget(box(btn("返回",dialog.reject,"prev",kind="flat"),label("电脑机位时间偏移","heading"), None))
        layout.addStretch()
        devices = {k: v.device for k,v in s.views.items()}
        layout.addWidget(
            note(
                "电脑相机和 RTSP 记录主机收帧时间。用共同事件核对后再勾选。"
                "正值会从该机位的收帧时间中扣除对应秒数。"
            )
        )
        fields = {}
        for name, view in s.views.items():
            if view.camera:
                c = QDoubleSpinBox()
                c.setRange(-5, 5)
                c.setDecimals(4)
                c.setSingleStep(0.001)
                c.setSuffix(" 秒")
                c.setValue(s.sync_options.get(name, 0.0))
                fields[name] = c
        layout.addWidget(form(*[(f"机位 {int(k[3:])}", v) for k,v in fields.items()]))
        verified = check("已核对各机位时间对应，允许按收帧时间估计三维", bool(s.sync_options))
        layout.addWidget(verified)
        layout.addStretch()
        layout.addWidget(box(None, btn("应用", dialog.accept, primary=True)))
        def apply():
            if s.busy or devices != {k:v.device for k,v in s.views.items()}:
                s.error = "机位或录制状态已变，请重新核对时间。"
                return
            s.sync_options = {k: c.value() for k, c in fields.items()} if verified.isChecked() else {}
            s.new_epoch()
            self.origin_display()
        dialog.accepted.connect(apply)
        dialog.finished.connect(lambda *_: setattr(self, "time_dialog", None))
        present_inline(self.body, dialog)

    def layout_options(self):
        menu = QMenu(self)
        location = menu.addMenu("曲线位置")
        for code, text in (("auto", "自动"), ("right", "画面右侧"), ("bottom", "画面下方"), ("top", "画面上方")):
            action = location.addAction(text)
            action.setCheckable(True)
            action.setChecked(code == self.plot_location)
            action.triggered.connect(lambda checked=False, key=code: self.position_plot(key))
        side = menu.addAction("宽度足够时在画面旁显示指标")
        side.setCheckable(True)
        side.setChecked(self.side_values)
        side.toggled.connect(self.position_values)
        menu.addSeparator()
        visible = menu.addAction("显示相机画面")
        visible.setCheckable(True)
        visible.setChecked(self.preview.isChecked())
        visible.toggled.connect(self.preview.setChecked)
        for k, v in self.session.views.items():
            a = menu.addAction(f"显示机位 {int(k[3:])}")
            a.setToolTip(v.title)
            a.setCheckable(True)
            a.setChecked(k not in self.concealed)
            a.toggled.connect(lambda on, n=k: self.show_view(n, on))
        menu.addSeparator()
        for k, text in (
            ("image", "原始画面"),
            ("bones", "骨架连线"),
            ("dots", "关节点"),
            ("names", "点位名称"),
            ("scores", "置信度"),
            ("trails", "腕踝轨迹"),
            ("angles", "投影角度"),
        ):
            a = menu.addAction(text)
            a.setCheckable(True)
            a.setChecked(self.layers[k])
            a.toggled.connect(lambda val, key=k: self.layer(key, val))
        menu.addSeparator()
        menu.addAction("恢复全部机位", lambda: self.show_view("", True))
        anchor = self.options if self.views_btn.isHidden() else self.views_btn
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def layer(self, key, value):
        self.layers[key] = value
        if key != "image" and value:
            self.bones.setChecked(True)
        for t in self.tiles.values():
            t.image.update()

    def show_view(self, key, on):
        if key:
            (self.concealed.discard if on else self.concealed.add)(key)
        else:
            self.concealed.clear()
        self.focused = ""
        self.arrange()

    def zoom(self, key):
        self.focused = "" if key == self.focused else key
        self.arrange()

    def focus(self, key, x, y, lock):
        v = self.session.views[key]
        image = self.tiles[key].image
        if v.camera or not image.frame:
            return
        if time.perf_counter() - image.frame.received > 0.6:
            raise ValueError("画面未更新，恢复后再对焦。")
        self.control.focus(
            v.device, x, y, lock, session=image.frame.meta.get("session"), displayed=image.frame.meta
        )
        image.marker = (x, y, time.monotonic() + 1)
        image.update()

    def phone_settings(self, d, advanced=False):
        s = self.session
        settings = s.phone_options(d)
        if advanced:
            next_value = realtime_controls.advanced(self, self.control.phone(d).status, settings)
        else:
            self.configs, self.chosen = {d: settings}, set()
            type(self.mobile).settings(self, d)
            next_value = self.configs[d] if d in self.chosen else None
        if next_value:
            s.configs[d] = next_value
            self.remember_modes()
            if self.control.phone(d).status.get("remote"):
                self.control.camera(d, **next_value)

    def remember_modes(self):
        s = self.session
        self.mobile.configs.update(s.configs)
        self.mobile.chosen.update(s.configs)
        self.host.prefs.setValue("mobile/configs", json.dumps(self.mobile.configs))
        self.host.prefs.setValue("mobile/chosen", json.dumps(sorted(self.mobile.chosen)))

    def batch(self, d):
        s = self.session
        request = s.phone_options(d)
        if not confirm(
            self,
            "批量调整录像参数",
            "将分辨率、帧率、对焦与曝光锁定、防抖及录音应用到其他手机。请逐机核对实际设置。",
            "应用",
        ):
            return
        messages = []
        for key, v in s.views.items():
            if v.device == d or v.camera:
                continue
            status = self.control.phone(v.device).status
            target = realtime_controls.match_mode(request, status)
            if not target:
                messages.append(key + " 不支持，已保留原参数")
                continue
            s.configs[v.device] = target
            if status.get("remote"):
                self.control.camera(v.device, **target)
                messages.append(key + " 已发送，等待回报")
            else:
                messages.append(key + " 准备时核对")
        self.remember_modes()
        s.notice = "　".join(messages)

    def slot_menu(self, key):
        s = self.session
        v = s.views[key]
        d = v.device
        menu = QMenu(self)

        def option(text, fn, enabled=True):
            menu.addAction(text, lambda *_: self.run(fn)).setEnabled(enabled)

        option("设为主机位", lambda: self.reference(key))
        option("恢复多画面" if self.focused else "放大", lambda: self.zoom(key))
        option("隐藏这一路", lambda: self.show_view(key, False))
        option("机位已移动", lambda: self.moved(key))
        can_change = not s.busy and not self.control.active
        if len(s.views) > 1:
            number = int(key[3:])
            option("向前调整机位顺序", lambda: self.swap(number, number - 1), can_change and number > 1)
            option("向后调整机位顺序", lambda: self.swap(number, number + 1), can_change and number < len(s.views))
        if v.camera:
            menu.addSeparator()
            option("重新连接相机", lambda: s.reconnect(key),
                   can_change and v.camera.can_reopen and bool(v.camera.error) and not v.camera.recovering)
        else:
            menu.addSeparator()
            st = self.control.phone(d).status
            remote = st.get("remote") is True
            option("录像参数", lambda: self.phone_settings(d), can_change)
            option("曝光、白平衡与变焦", lambda: self.phone_settings(d, True), can_change and remote)
            option("将录像规格应用到其他手机", lambda: self.batch(d), can_change)
            option("恢复自动对焦", lambda: self.control.focus(d, auto=True), remote and not s.recording)
            if st.get("paused"):
                option("恢复相机", lambda: self.control.resume_camera(d), can_change)
            else:
                option("暂停相机", lambda: self.control.camera(d, pause=True), can_change and remote)
            option(
                "恢复亮度" if st.get("dim") else "调暗屏幕",
                lambda: self.control.camera(d, dim=not st.get("dim")),
                remote,
            )
            option(
                "显示手机取景" if st.get("hidden") else "隐藏手机取景",
                lambda: self.control.camera(d, hidden=not st.get("hidden")),
                remote,
            )
            option("识别这部手机", lambda: self.control.link.send(d, type="identify"))
        menu.addSeparator()
        option("移除机位", lambda: self.drop(key), can_change)
        b = self.tiles[key].menu
        menu.exec(b.mapToGlobal(b.rect().bottomLeft()))

    def drop(self, key):
        self.session.remove(key)
        self.concealed.clear()
        self.focused = ""
        self.origin_display()

    def swap(self, i, j):
        s = self.session
        self.manual_order = True
        a, b = f"cam{i:02d}", f"cam{j:02d}"
        s.views[a], s.views[b] = s.views[b], s.views[a]
        s.sync_options.clear()
        s.new_epoch()
        self.origin_display()

    def moved(self, key):
        s = self.session
        s.views[key].moved += 1
        if s.recording and s.geometry_log:
            s.geometry_log.observe(s.snapshot())
        s.new_epoch()
        self.origin_display()
        s.notice = key + " 已移动，请重新核对外参"

    def reference(self, key):
        self.session.reference = key
        self.session.new_epoch()
        self.origin_display()

    def tile(self, key):
        image = Picture()
        self.panel.bind_picture(image, key)
        image.layers = self.layers
        image.enlarged.connect(lambda: self.zoom(key))
        image.focusAt.connect(lambda x, y, lock: self.run(lambda: self.focus(key, x, y, lock)))
        image.setToolTip("双击放大或恢复。支持的手机可轻点对焦、长按锁焦。")
        text = label("", "status")
        text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        menu = btn("", lambda: self.slot_menu(key), "tune", kind="flat")
        menu.setToolTip("机位设置")
        menu.setAccessibleName("机位设置")
        menu.setFixedWidth(38)
        edit_readouts = self.panel.camera_button(image)
        tile = col(box((text, 1), edit_readouts, menu, gap=3), (image, 1), gap=1)
        image.update_editor()
        tile.image, tile.text, tile.menu = image, text, menu
        return tile

    def remember_layout(self):
        if self.layout_key and self.grid.count():
            self.host.prefs.setValue(self.layout_key, self.grid.saveState())
            for i, row in enumerate(self.rows):
                self.host.prefs.setValue(self.layout_key + f"/row{i}", row.saveState())

    def position_plot(self, key):
        self.plot_location = key
        self.host.prefs.setValue("realtime/plotLocation", key)
        self.placement = None
        self.arrange()

    def position_values(self, enabled):
        self.side_values = enabled
        self.host.prefs.setValue("realtime/sideValues", enabled)
        self.placement = None
        self.arrange()

    def remember_split(self, *_):
        if self.placement and self.panel.plot.isChecked() and self.metrics.isChecked():
            sizes = self.body.sizes()
            if all(sizes):
                self.host.prefs.setValue(self.split_key, sizes[self.body.indexOf(self.panel)] / sum(sizes))
        self.fit_views()

    def fit_views(self):
        if not self.placement:
            return
        state, plan = self.placement
        aspects = state[2]
        rows = max(1, math.ceil(len(aspects) / plan.columns))
        h = max(80, self.wall.height() // rows - 41)
        wide = max((sum(aspects[i:i+plan.columns]) for i in range(0, len(aspects), plan.columns)), default=0)
        ideal = round(h * wide) + 5 * (plan.columns - 1)
        room = self.wall.width()
        beside_camera = bool(self.side_values and not plan.side and self.metrics.isChecked()
                     and not self.three.isChecked() and 1 <= len(aspects) <= 2
                     and room - max(ideal, 225 * len(aspects)) >= (354 if len(aspects) == 1 else 455)
                     and self.session.reference in self.tiles and self.wall.height() >= 267 and not self.focused)
        column = self.metrics.isChecked() and plan.side and self.wall.isVisible()
        aside = beside_camera or column
        if self.numbers.column != column:
            self.numbers.column = column
            if column:
                self.panel.layout().insertWidget(0, self.numbers)
                self.numbers.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            else:
                self.video_stage.layout().addWidget(self.numbers, 1)
                self.numbers.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            self.numbers.setVisible(aside)
            self.panel.set_aside(aside)
        self.grid.setMaximumWidth(max(225 * len(aspects), ideal) if beside_camera else 16777215)
        if beside_camera:
            self.video_stage.layout().setStretch(0, max(225 * len(aspects), ideal))
            self.video_stage.layout().setStretch(1, min(544, max(300, room - ideal - 16)))
        self.video_stage.setMaximumWidth(max(225 * len(aspects),ideal) + 560 if beside_camera else
                                         16777215 if not aspects else max(215 * plan.columns, ideal))
        self.numbers.pictures = {k:v.image for k,v in self.tiles.items()} if aside else {}
        if aside != (not self.numbers.isHidden()):
            self.numbers.setVisible(aside)
            self.panel.set_aside(aside)
        elif aside:
            self.numbers.refresh()

    def _layout(self, visible):
        from .monitor_layout import placement
        ratios = []
        for key in visible:
            frame = self.session.views[key].frame
            ratios.append(frame.image.shape[1] / frame.image.shape[0] if frame is not None else 16 / 9)
        w, h = self.body.width(), self.body.height()
        plot = self.metrics.isChecked() and self.panel.plot.isChecked()
        model = self.three.isChecked()
        state = (w, h, tuple(ratios), plot, model, self.metrics.isChecked(), self.plot_location)
        if self.placement is None or self.placement[0] != state:
            plan = placement(w, h, ratios, plot=plot, model=model, preference=self.plot_location)
            self.placement = state, plan
            self.body.setOrientation(Qt.Horizontal if plan.side else Qt.Vertical)
            upper = self.plot_location == "top" and not plan.side
            if self.body.indexOf(self.panel) != int(not upper):
                self.body.insertWidget(0, self.panel if upper else self.wall)
            self.fit_views()
            if self.metrics.isChecked():
                total = w if plan.side else h
                graph = plan.graph if plot else self.panel.bar.sizeHint().height()
                direction = "right" if plan.side else "top" if upper else "bottom"
                self.split_key = f"realtime/split/{direction}-{len(ratios)}-{int(model)}"
                fraction = self.host.prefs.value(self.split_key)
                if plot and fraction is not None:
                    try:
                        graph = round(total * min(.8, max(.12, float(fraction))))
                    except (TypeError, ValueError):
                        pass
                sizes = [max(110, total - graph), graph]
                self.body.setSizes(sizes[::-1] if upper else sizes)
            if plan.model:
                self.wall.setSizes([max(130, w - (plan.graph if plan.side else 0) - plan.model), plan.model])
        return self.placement[1].columns

    def arrange(self):
        s = self.session
        visible = (
            [k for k in s.views if k not in self.concealed and (not self.focused or self.focused == k)]
            if self.preview.isChecked()
            else []
        )
        has_views = bool(s.views)
        self.body.setVisible(has_views)
        self.video_stage.setVisible(bool(visible))
        self.video_shell.setVisible(bool(visible))
        self.grid.setVisible(bool(visible))
        self.stick_panel.setVisible(has_views and self.three.isChecked())
        self.panel.setVisible(has_views and self.metrics.isChecked())
        self.wall.setVisible(bool(visible) or self.three.isChecked())
        cols = self._layout(visible)
        ratios = self.placement[0][2]
        sig = (tuple((k, v.device) for k, v in s.views.items()), tuple(visible), cols,
               tuple(round(k, 2) for k in ratios))
        if sig != self.signature:
            self.remember_layout()
            self.signature = sig
            for row in self.rows:
                row.hide()
                row.setParent(None)
                row.deleteLater()
            self.rows, self.tiles = [], {}
            n = len(visible)
            # Do not apply widths from an all-landscape placeholder to a portrait or mixed rig.
            aspects = "-".join(str(round(r * 100)) for r in ratios)
            self.layout_key = f"realtime/layout{n}-{cols}-{aspects}"
            for start in range(0, n, cols):
                row = QSplitter(Qt.Horizontal)
                row.setChildrenCollapsible(False)
                for k in visible[start : start + cols]:
                    self.tiles[k] = self.tile(k)
                    row.addWidget(self.tiles[k])
                self.grid.addWidget(row)
                state = self.host.prefs.value(self.layout_key + f"/row{len(self.rows)}")
                if state:
                    row.restoreState(state)
                else:
                    row.setSizes([round(r * 500) for r in ratios[start:start+cols]])
                self.rows.append(row)
            if state := self.host.prefs.value(self.layout_key):
                self.grid.restoreState(state)
        self.tools.setVisible(has_views)
        busy = bool(s.busy or self.control.active)
        show_add = has_views or any(self.control.phone(d).online for d in self.control.link.devices())
        self.add_device.setVisible(show_add and not busy)
        self.calibrate.setVisible(has_views and len(s.views) > 1 and self.width() >= 1060)
        self.views_btn.setVisible(has_views and self.width() >= 940)
        self.full.setVisible(has_views)
        self.mode.setVisible(has_views and (self.bones.isChecked() or self.metrics.isChecked() or self.three.isChecked()))
        self.actions.setVisible(has_views or bool(s.saved or s.busy or self.control.active))
        self.bottom_rule.setVisible(not self.actions.isHidden())
        self.panel.set_reference(s.reference)
        self.panel.set_overlays(self.metrics.isChecked(), visible)
        self.fit_views()
        self.spatial_status()
        self.empty.setVisible(not has_views)

    def details(self):
        s = self.session
        dlg, layout = prompt(self, "实时采集详情", 618)
        from PySide6.QtWidgets import QPlainTextEdit

        field = QPlainTextEdit()
        field.setReadOnly(True)
        layout.addWidget(field)
        layout.addWidget(box(None, btn("完成", dlg.accept, primary=True)))
        dlg.resize(620, 520)

        def update():
            output = []
            if s.output:
                output.extend([s.output.name, "采集编号  " + s.take, ""])
            for key, v in s.views.items():
                f = v.frame
                output.append(f"{key}　{v.title}　{v.issue}")
                if v.camera:
                    output.append(f"读取 {v.camera.read_count} 帧　写入 {v.camera.written} 帧　主机收帧时间")
                    if v.camera.source.isdigit():
                        output.append(
                            f"请求 {v.camera.size or '默认尺寸'}　{v.camera.requested_fps} 帧/秒　"
                            f"驱动回报帧率 {v.camera.driver_fps or '未知'}"
                        )
                        output.append(v.camera.spec_problem())
                else:
                    st = self.control.phone(v.device).status
                    version, protocol, warning = phone_capabilities(st, self.is_legacy(v))
                    transport = "USB 调试" if st.get("usbTest") is True else "局域网"
                    output.append(f"手机应用 {version}　{transport}　{protocol}")
                    if warning:
                        output.append(warning)
                    stats = st.get("previewStats")
                    if isinstance(stats, dict):
                        for key_name, name in (("camera", "相机回调"), ("input", "取出预览"),
                                               ("screen", "手机绘制"), ("send", "发送完成")):
                            output.append(f"{name}　{stats.get(key_name + 'Hz', '—')} 帧/秒　"
                                          f"间隔 P95 {stats.get(key_name + 'GapP95Ms', '—')} ms　"
                                          f"最长 {stats.get(key_name + 'GapMaxMs', '—')} ms")
                        output.append(f"节奏跳过 {stats.get('cadenceSkipped', '—')} 帧　"
                                      f"处理忙 {stats.get('captureSkipped', '—')} 帧　"
                                      f"手机显示跳过 {stats.get('screenSkipped', '—')} 帧")
                        if stats.get("reason"):
                            output.append(str(stats["reason"]))
                    output.append("请求  " + mode_text(s.configs.get(v.device, {})))
                    current = st.get("viewConfig") if st.get("state") in ("idle", "saved", "error") else None
                    output.append("设备回报  " + parameters(current or st.get("config", {}), detailed=True))
                    output.append(
                        f"监看发送 {st.get('previewSent', '—')} 帧　编码跳过 {st.get('previewEncoderSkips', '—')} 帧　"
                        f"网络跳过 {st.get('previewNetworkSkips', '—')} 帧"
                    )
                    free = st.get("free", 0)
                    output.append(
                        f"电量 {st.get('battery', '—')}%　可用 {free / 1e9:.1f} GB　温度状态 {st.get('thermal', '—')}"
                    )
                    output.append(st.get("commandResult") or st.get("message") or "")
                if f:
                    output.append(
                        f"接收 {f.meta.get('received', v.count)} 帧　画面 {f.image.shape[1]} × {f.image.shape[0]}　"
                        f"{f.meta.get('codec', '')}　最近帧号 {f.index}"
                    )
                    if f.meta.get("decoded"):
                        output.append(
                            f"解码 {f.meta['decoded']} 帧　跳过 {f.meta.get('decoder_skips', 0)} 帧　"
                            f"最近解码 {f.meta.get('decode_ms', '—')} ms"
                        )
                    if f.meta.get("fallback"):
                        output.append(str(f.meta["fallback"]))
                    clock = f.meta.get("clock")
                    if clock:
                        output.append(
                            f"校时不确定度 {f.uncertainty * 1000:.2f} ms　"
                            f"往返 {clock['rtt_ns'] / 1e6:.1f} ms　漂移估计 {clock.get('drift_ppm') or '待积累'} ppm"
                        )
                    elif not v.camera:
                        output.append("缺少可比较的拍摄时间，暂停该机位的多目重建。")
                if key in self.tiles:
                    pic = self.tiles[key].image
                    output.append(f"绘制新帧 {pic.paints} 帧　{fps(pic.displayed):.1f} 帧/秒")
                    if pic._lag is not None:
                        output.append(f"叠加内容与画面收帧相差 {pic._lag} ms")
                output.append("")
            if s.last_result:
                r = s.last_result
                output.append(
                    f"{r['backend']}　处理 {r.get('processing_ms', 0):.1f} ms　跳过 {s.timeline.skipped} 帧"
                )
                output.append(str(r["status"]))
                output.extend(str(reason) for reason in r["quality"].get("reasons", []))
                if len(self.samples) > 1:
                    output.append(f"分析返回 {fps(self.samples):.1f} 组/秒")
                output.append("当前取景可用的三维点数  " + str(len(r.get("points3d", {}))))
                for name, view in r["quality"].get("views", {}).items():
                    issue = view.get("reason") or view.get("geometry")
                    if issue:
                        output.append(f"{name}　{issue}")
            output.append("处理耗时不含曝光、传输与屏幕呈现。主机收帧时间不能证明同时曝光。")
            scroll = field.verticalScrollBar().value()
            field.setPlainText("\n".join(map(str, output)))
            field.verticalScrollBar().setValue(scroll)

        timer = QTimer(dlg)
        timer.timeout.connect(update)
        timer.start(700)
        update()
        dlg.exec()
        timer.stop()
        dlg.deleteLater()

    def is_legacy(self, view):
        data = getattr(self.control.link, "images", {}).get(view.device)
        return bool(data and isinstance(data[1], bytes) and
                    view.device not in getattr(self.control.link, "frames", {}))

    def discover(self):
        s = self.session
        if s.busy:
            return
        peers = self.control.link.devices()
        if self.control.active:
            for d, number in sorted(self.control.active["cameras"].items(), key=lambda item: item[1]):
                s.add(d, device_name(peers, d), observer=True)
            return
        order = [d for _, d in sorted(self.desired.items()) if d]
        before = len(s.views)
        for d in dict.fromkeys([*order, *(peers if self.allow_auto else [])]):
            if d in s.ignored or d not in peers or not self.control.phone(d).online:
                continue
            s.add(d, device_name(peers, d))
            if not s.configs.get(d) and self.control.phone(d).status.get("caps"):
                s.phone_options(d)
        if (
            order
            and len(s.views) != before
            and not self.manual_order
            and not any(v.camera for v in s.views.values())
        ):
            priority = {d: i for i, d in enumerate(order)}
            ordered = sorted(s.views.values(), key=lambda v: priority.get(v.device, len(priority)))
            s.views = {f"cam{i:02d}": v for i, v in enumerate(ordered, 1)}
            self.origin_display()

    def refresh(self):
        s = self.session
        interval = 6 if self.isVisible() or (s.recording and s.data) else 90
        if self.timer.interval() != interval:
            self.timer.setInterval(interval)
        self.arrange()
        self.update_actions()
        now = time.perf_counter()
        for key, tile in self.tiles.items():
            v = s.views[key]
            f = v.frame
            stale = f and now - f.received > 0.65
            info = v.issue or ""
            if not v.camera and not info:
                st = self.control.phone(v.device).status
                if st.get("config", {}).get("focusLockLost"):
                    info = "对焦锁定已中断"
                elif st.get("state") == "ready":
                    info = "已就绪"
                elif st.get("paused"):
                    info = "已暂停"
            elif v.camera and not info:
                info = getattr(v.camera, "recovery_note", "")
            if stale:
                info = f"画面已停 {now - f.received:.1f} 秒　" + info
            rate = fps(tile.image.displayed)
            pos = int(key[3:])
            plan = (
                self.control.active.get("plan", ())
                if s.owns_control
                else (self.mobile.plan if s.project is self.host.workspace and s.project else ())
            )
            name = plan[pos - 1] if pos <= len(plan) else f"机位 {pos}"
            if len(s.views) == 1 and not plan:
                name = "电脑摄像头" if v.camera and v.camera.source.isdigit() else "网络相机" if v.camera else "手机"
            elif key == s.reference:
                name += "（主机位）"
            text = name
            text += ("　" + info) if info else ""
            tile.text.setText(tile.text.fontMetrics().elidedText(text, Qt.ElideRight, max(110, tile.text.width())))
            hint = [v.title, info]
            if f and not stale and rate:
                hint.append(f"画面更新 {rate:.1f} 帧/秒")
            if not v.camera:
                hint.append(self.control.phone(v.device).status.get("commandResult"))
            tile.text.setToolTip("\n".join(str(part) for part in hint if part))
            style = "color:#91451e" if stale or v.issue else ""
            if tile.text.styleSheet() != style:
                tile.text.setStyleSheet(style)
        msg = ""
        if s.armed:
            count = sum(self.control.ready(d) for d in s.phones)
            msg = "设备已就绪" if count == len(s.phones) else f"已就绪 {count + len(s.local)}/{len(s.views)} 路"
            issue = next(
                (
                    f"{s.phones[d]} 号机位 · {self.control.readiness_issue(d)}"
                    for d in s.phones
                    if not self.control.ready(d)
                ),
                "",
            )
            if issue:
                msg += "　" + issue
            elif s.raw and len(s.views) > 1:
                msg += "　开录后拍两次手，结束前再拍一次"
        elif s.recording:
            count = sum(
                self.control.phone(d).online
                and self.control.phone(d).status.get("state") == "recording"
                and self.control.phone(d).status.get("capture") == s.take
                for d in s.phones
            )
            count += sum(
                v.camera is not None and not v.camera.error and v.camera.written > 0 for v in s.views.values()
            )
            msg = ("正在录像并保存运动数据" if s.data else "正在录像") if s.raw else "正在保存运动数据"
            if s.raw and count < len(s.views):
                msg = f"已开录 {count}/{len(s.views)} 路，请核对其余机位"
        elif self.control.started:
            msg = "停录待确认，请检查对应手机" if self.control.active.get("stop") else "手机录像中"
        elif s.views:
            msg = "" if self.preview.isChecked() else "已隐藏画面"
        else:
            msg = ""
        if self.needs_model() and s.views:
            if s.engine and not s.engine.ready:
                msg += "　正在载入骨架模型"
            elif self.last_space == "2d" and (
                s.settings["mode"] == "mono" or (s.cameras and s.settings["mode"] == "auto")
            ) and self.metrics.isChecked():
                msg += "　三维暂不可用，正在显示二维读数"
        if s.last_receipt and not s.busy:
            msg += "　已核收 %d/%d 路" % s.last_receipt
        if not msg and s.notice:
            msg = "已保存" if s.notice.startswith("已结束") else s.notice
        if s.busy and s.output and s.output.name != self.host.current_project:
            msg = f"{s.output.name}　{msg}"
        self.state.setText(msg.strip())
        self.state.setToolTip("\n".join(filter(None, (msg.strip(), s.output.name if s.output else "", s.notice))))
        problem = s.error or self.control.link.error or self.control.warning
        if not problem and s.invalid:
            problem = "请重新核对空间标定。" + next(iter(s.invalid.values()))
        if not problem:
            for k, v in s.views.items():
                if not v.camera and self.is_legacy(v):
                    _, _, warning = phone_capabilities(self.control.phone(v.device).status, True)
                    if warning:
                        problem = f"机位 {int(k[3:])}　{warning}"
                        break
        self.issue.setText(
            self.issue.fontMetrics().elidedText(problem, Qt.ElideRight, max(300, self.width() - 90))
        )
        self.issue.setToolTip(problem)
        self.issue.setVisible(bool(problem))
        self.refresh_bar()

    def display(self, frames, result):
        s = self.session
        now = time.perf_counter()
        self.costs.append(result["processing_ms"])
        self.samples.append(now)
        for key, f in frames.items():
            tile = self.tiles.get(key)
            if tile:
                tile.image.set_observation(
                    f, result["points2d"].get(key, {}), result["scores"].get(key, {}),
                    result["metrics2d"].get(key, {}),
                )
        if not result.get("primary_updated", True):
            return
        self.last_space = result.get("space")
        self.last_result = now
        if self.three.isChecked():
            if result["quality"].get("segment_changed"):
                self.sticks.center = None
            self.sticks.set_result(result)
            self.sticks.message = (
                "请让身体完整入画" if s.settings["mode"] == "mono" else
                "请先完成空间标定" if not s.cameras else "请检查相机对时和共同视野"
            )
            self.sticks.update()
        if self.metrics.isChecked():
            t = (result["time_s"] if result.get("time_s") is not None else now) - s.origin
            self.panel.add(max(0.0, t), result, s.reference)

    def tick(self):
        s = self.session
        if not (self.isVisible() or s.busy or s.jobs or s.owns_control):
            self.timer.stop()
            return
        now = time.perf_counter()
        if now - self.last_poll >= 0.10:
            self.last_poll = now
            finishing = bool(s.jobs or s.owns_control)
            try:
                s.poll()
                if self.isVisible():
                    self.discover()
                    self.sync_preview()
                self.refresh()
            except Exception as exc:
                s.error = str(exc)
            if finishing and not self.isVisible() and s.error and self.background_error != s.error:
                self.background_error = s.error
                self.host.message(s.error)
        if not (self.isVisible() or s.recording):
            return
        model = self.needs_model()
        try:
            response = s.observe(model and not self.deferred)
            if response and self.isVisible():
                self.display(*response)
        except Exception as exc:
            s.error = f"实时处理已暂停。{exc}"
            if s.measure:
                s.measure.interruptions.append(dict(time_s=now - s.measure.origin, reason=s.error))
            s.stop_model()
            self.deferred = True
            self.origin_display()
        if not self.isVisible():
            return
        now = time.perf_counter()
        if self.last_result and now - self.last_result > 0.25:
            self.last_result = 0.0
            self.panel.expire()
            self.sticks.points = {}
            self.sticks.update()
        for key, tile in self.tiles.items():
            v = s.views.get(key)
            if not v or not v.frame:
                continue
            tile.image.show_live(v.frame, self.bones.isChecked(), self.metrics.isChecked(), now)

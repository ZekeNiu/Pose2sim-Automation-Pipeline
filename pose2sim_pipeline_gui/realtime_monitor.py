"""Single live monitor for both the project workflow and quick observation."""

from __future__ import annotations

from collections import deque
import json
import math
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import QDialog, QMenu, QSplitter, QVBoxLayout, QSizePolicy

from . import realtime_controls
from .lab_capture import device_name, mode_text, pair_dialog, parameters
from .lab_ui import box, col, btn, check, combo, confirm, label, line, note, prompt
from .realtime_records import records
from .realtime_session import Session
from .realtime_views import MetricPanel, Picture, Skeleton
from .workspace import ProjectWorkspace, list_projects


def fps(times):
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0


def open_review(parent, workspace):
    from .realtime_review import ReviewDialog

    if not workspace or not (sessions := records(workspace.project_dir)):
        raise ValueError("该项目没有实时运动数据。")
    path = sessions[0]
    if len(sessions) > 1:
        dlg, layout = prompt(parent, "选择运动记录", 490)
        pick = combo([(p.parent.name, p) for p in sessions])
        layout.addWidget(pick)
        layout.addWidget(box(None, btn("取消", dlg.reject), btn("回看", dlg.accept, primary=True)))
        if not dlg.exec():
            return
        path = pick.currentData()
    dialog = ReviewDialog(parent, path)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.show()


class Monitor(QDialog):
    def __init__(self, host):
        super().__init__(host, Qt.Window)
        self.host = host
        self.setWindowTitle("实时监看 · MotionLab")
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
        self.last_draw = {}
        self.last_status = self.last_result = self.last_stats = self.last_poll = 0.0
        self.deferred = False
        self.cal_dialog = None
        self.samples = deque(maxlen=150)
        self.costs = deque(maxlen=150)
        self.gaps = {}
        self.layout_key = ""
        self.panel = None
        self.title = label("实时监看", "title")
        self.add_phone = btn("添加手机", lambda: self.run(self.pair), "add")
        self.add_pc = btn("添加相机", lambda: self.run(self.connect_local), "cam")
        self.options = btn("更多", self.more)
        self.preview = check("画面", True)
        self.bones = check("骨架")
        self.three = check("三维")
        self.metrics = check("读数")
        self.mode = combo([("自动", "auto"), ("二维", "2d"), ("单目估计", "mono")])
        self.mode.setFixedWidth(122)
        self.quality = combo([("快速", "fast"), ("均衡", "balanced"), ("高精度", "accurate")])
        self.quality.setCurrentIndex(1)
        self.quality.setFixedWidth(103)
        self.calibrate = btn("空间标定", lambda: self.run(self.calibration), "cal", kind="flat")
        self.full = btn("全屏", self.fullscreen, kind="flat")
        self.views_btn = btn("布局", self.layout_options, "layout", kind="flat")
        self.empty = col(
            None,
            label("连接相机，开始观察动作", "title"),
            note("添加手机可使用现有局域网，也可以由电脑创建临时网络。"),
            box(
                btn("添加手机", self.add_phone.click, "add", True),
                btn("电脑相机、USB 或 RTSP", self.add_pc.click, "cam"),
                None,
            ),
            None,
            gap=15,
            margins=(32, 16, 32, 16),
        )
        self.grid = QSplitter(Qt.Vertical)
        self.grid.setChildrenCollapsible(False)
        self.sticks = Skeleton()
        self.stick_panel = self.sticks.panel()
        self.stick_panel.hide()
        self.wall = QSplitter(Qt.Horizontal)
        self.wall.setChildrenCollapsible(False)
        self.wall.addWidget(self.grid)
        self.wall.addWidget(self.stick_panel)
        self.wall.setStretchFactor(0, 3)
        self.wall.setStretchFactor(1, 2)
        self.body = QSplitter(Qt.Vertical)
        self.body.setChildrenCollapsible(False)
        self.body.addWidget(self.wall)
        self.panel = MetricPanel()
        self.panel.hide()
        self.body.addWidget(self.panel)
        self.body.setSizes([500, 205])
        self.state = label("", "status")
        self.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.issue = label("", "muted")
        self.issue.setStyleSheet("color:#91451e")
        self.issue.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.save_video, self.save_data = check("保存原片"), check("保存运动数据")
        self.target = btn("自动新建项目", self.destination, kind="flat")
        self.review = btn("回看", lambda: self.run(self.review_last), kind="flat")
        self.cancel = btn("取消准备", lambda: self.run(self.session.stop))
        self.act = btn("准备录像", lambda: self.run(self.action), primary=True)
        self.resolve = btn("核实停录", self.mobile.resolve_stops)
        self.elapsed = label("", "number")
        self.notice = label("", "muted")
        self.notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.info = btn("详情", self.details, kind="flat")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        self.tools = box(
            self.preview,
            self.bones,
            self.three,
            self.metrics,
            self.mode,
            self.quality,
            None,
            self.calibrate,
            self.views_btn,
            self.full,
            gap=7,
        )
        layout.addWidget(
            col(
                box(self.title, (self.notice, 1), self.add_phone, self.add_pc, self.options),
                line(),
                self.tools,
                self.empty,
                (self.body, 1),
                box((self.state, 1), self.info),
                self.issue,
                line(),
                box(
                    self.save_video,
                    self.save_data,
                    self.target,
                    None,
                    self.elapsed,
                    self.review,
                    self.resolve,
                    self.cancel,
                    self.act,
                    gap=8,
                ),
                margins=(20, 16, 20, 16),
                gap=9,
                name="sheet",
            )
        )
        for button in self.findChildren(type(self.act)):
            button.setAutoDefault(False)
        self.shortcut = QShortcut(QKeySequence("F11"), self, activated=self.fullscreen)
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

    def enter(self, project=False, sources=(), with_data=False):
        s = self.session
        if not s.busy and not self.isVisible():
            s.error = s.notice = s.take = ""
            s.output = s.saved = s.last_receipt = None
            self.focused = ""
            self.concealed.clear()
            self.manual_order = self.deferred = False
            self.allow_auto = not sources and not (project and self.mobile.plan)
            s.project = self.host.workspace if project and not self.host.batch else None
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
        self.show()
        self.raise_()
        self.activateWindow()
        if self.control and self.control.link.devices():
            self.control.link.open()
        self.timer.setInterval(12)
        self.timer.start()
        self.refresh()

    def origin_display(self):
        self.panel.clear()
        self.last_draw.clear()
        self.samples.clear()
        self.costs.clear()
        self.last_result = 0.0
        self.sticks.center = None
        self.sticks.points = {}
        self.sticks.update()

    def destination(self):
        s = self.session
        dlg, layout = prompt(self, "保存到项目", 502)
        target = combo([("自动新建项目", "")] + [(name, name) for name in list_projects()])
        if s.project:
            target.setCurrentIndex(max(0, target.findData(s.project.name)))
        layout.addWidget(target)
        layout.addWidget(note("每次测量独立保存。已有录像、运动数据或分析结果的项目将保留原样。"))
        layout.addWidget(box(None, btn("取消", dlg.reject), btn("选择", dlg.accept, primary=True)))
        if dlg.exec():
            s.project = ProjectWorkspace(target.currentData()) if target.currentData() else None
            self.refresh()
        dlg.deleteLater()

    def connect_local(self):
        if options := realtime_controls.camera_selector(self):
            self.session.attach(*options)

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
        if self.mode.currentData() == "mono":
            self.three.setChecked(True)

    def switch(self):
        self.deferred = False
        if self.sender() is self.metrics:
            self.panel.clear()
        for tile in self.tiles.values():
            tile.image.show_frame(None)
        self.refresh()

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self.full.setText("退出全屏" if self.isFullScreen() else "全屏")

    def reject(self):
        if self.isFullScreen():
            self.fullscreen()
        else:
            self.close()

    def closeEvent(self, event):
        self.remember_layout()
        if self.cal_dialog:
            self.cal_dialog.close()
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
            self.mobile.isVisible()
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
        bar.setVisible(s.busy)
        if s.busy:
            self.host.live_stop.setText("取消准备" if s.armed else "结束全部录像" if s.raw else "结束保存")
            self.host.live_notice.setText(s.output.name + "　" + self.state.text())

    def shutdown(self):
        self.timer.stop()
        if self.cal_dialog:
            self.cal_dialog.close()
        self.session.shutdown()

    def calibration(self):
        from .realtime_calibration import CalibrationDialog

        s = self.session
        if self.cal_dialog:
            self.cal_dialog.show()
            self.cal_dialog.raise_()
            return
        dlg = CalibrationDialog(
            self,
            s.project.project_dir if s.project else None,
            lambda: s.snapshot(analyzed=True),
            self.apply_calibration,
        )
        if s.cameras:
            dlg.set_active(s.cameras, s.calibration)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.destroyed.connect(lambda *_: setattr(self, "cal_dialog", None))
        self.cal_dialog = dlg
        dlg.show()

    def apply_calibration(self, cameras, meta):
        s = self.session
        if s.measure:
            from .capture_store import _save
            from .realtime_records import clean

            _save(
                s.measure.root / f"calibration_{time.time_ns()}.json",
                clean(dict(meta, effective_s=time.perf_counter() - s.measure.origin, enabled=bool(cameras))),
            )
        s.cameras, s.calibration = cameras, meta
        s.new_epoch()
        self.origin_display()
        self.sticks.show_ground = bool(meta.get("floor"))
        self.sticks.axes = bool(meta.get("vertical"))

    def action(self):
        s = self.session
        if s.recording:
            s.stop()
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
        for button in (self.add_pc, self.add_phone, self.save_video, self.save_data, self.target):
            button.setEnabled(not busy)
        self.mode.setEnabled(not s.busy)
        self.quality.setEnabled(not s.busy)
        self.target.setVisible((self.save_video.isChecked() or self.save_data.isChecked()) and not busy)
        dest = s.project.name if s.project else "自动新建项目"
        self.target.setText(self.target.fontMetrics().elidedText(dest, Qt.ElideRight, 145))
        self.target.setToolTip(dest)
        self.resolve.setVisible(
            any(self.control.needs_confirmation(d) for d in self.control.active.get("cameras", {}))
        )
        self.cancel.setVisible(s.armed)
        self.elapsed.setVisible(s.recording)
        if s.recording:
            elapsed = int(time.perf_counter() - s.origin)
            self.elapsed.setText(f"●  {elapsed // 60:02d}:{elapsed % 60:02d}")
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
        self.act.setVisible(busy or self.save_video.isChecked() or self.save_data.isChecked())
        self.act.setText(action)
        self.act.setEnabled(ready and time.monotonic() >= getattr(self, "deadline", 0))
        self.review.setVisible(not busy and bool(s.saved or s.project))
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
        dialog.show()

    def more(self):
        menu = QMenu(self)
        s = self.session
        menu.addAction("设备管理", self.mobile.devices).setEnabled(not self.control.active)
        menu.addAction("同步测试", self.mobile.target)
        menu.addAction("录后对齐核验", lambda: self.run(self.check_times)).setEnabled(
            not s.busy and bool(s.saved or s.project)
        )
        menu.addAction("电脑机位时间偏移", lambda: self.run(self.alignment)).setEnabled(
            not s.busy and any(v.camera for v in s.views.values())
        )
        excluded = self.control.link.devices()
        for d in excluded:
            if self.control.phone(d).online and all(v.device != d for v in s.views.values()):
                menu.addAction(
                    "添加 " + device_name(excluded, d),
                    lambda checked=False, k=d: self.run(lambda: s.add(k, device_name(excluded, k))),
                ).setEnabled(not s.busy)
        menu.addSeparator()
        menu.addAction("查看采集记录", self.details)
        menu.addAction("查看上次运动数据", lambda: self.run(self.review_last)).setEnabled(
            bool(s.saved or s.project)
        )
        menu.addAction("关闭监看窗口", self.close)
        menu.exec(self.options.mapToGlobal(self.options.rect().bottomLeft()))

    def alignment(self):
        from PySide6.QtWidgets import QDoubleSpinBox
        from .lab_ui import form

        s = self.session
        dialog, layout = prompt(self, "电脑机位时间偏移", 490)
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
        layout.addWidget(form(*fields.items()))
        verified = check("已核对各机位时间对应，允许按收帧时间估计三维", bool(s.sync_options))
        layout.addWidget(verified)
        layout.addWidget(box(None, btn("取消", dialog.reject), btn("应用", dialog.accept, primary=True)))
        if dialog.exec():
            s.sync_options = {k: c.value() for k, c in fields.items()} if verified.isChecked() else {}
            s.new_epoch()
            self.origin_display()
        dialog.deleteLater()

    def layout_options(self):
        menu = QMenu(self)
        for k, v in self.session.views.items():
            a = menu.addAction(f"显示 {k}  ·  {v.title}")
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
        menu.exec(self.views_btn.mapToGlobal(self.views_btn.rect().bottomLeft()))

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
        if not v.camera:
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
        s.new_epoch()
        self.origin_display()
        s.notice = key + " 已移动，请重新核对外参"

    def reference(self, key):
        self.session.reference = key
        self.session.new_epoch()
        self.origin_display()

    def tile(self, key):
        image = Picture()
        image.layers = self.layers
        image.enlarged.connect(lambda: self.zoom(key))
        image.focusAt.connect(lambda x, y, lock: self.run(lambda: self.focus(key, x, y, lock)))
        image.setToolTip("双击放大或恢复。支持的手机可轻点对焦、长按锁焦。")
        text = label("", "status")
        text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        menu = btn("•••", lambda: self.slot_menu(key), kind="flat")
        menu.setFixedWidth(49)
        tile = col(box((text, 1), menu), (image, 1), gap=1)
        tile.image, tile.text, tile.menu = image, text, menu
        return tile

    def remember_layout(self):
        if self.layout_key and self.grid.count():
            self.host.prefs.setValue(self.layout_key, self.grid.saveState())
            for i, row in enumerate(self.rows):
                self.host.prefs.setValue(self.layout_key + f"/row{i}", row.saveState())

    def arrange(self):
        s = self.session
        visible = (
            [k for k in s.views if k not in self.concealed and (not self.focused or self.focused == k)]
            if self.preview.isChecked()
            else []
        )
        sig = (tuple((k, v.device) for k, v in s.views.items()), tuple(visible))
        if sig != self.signature:
            self.remember_layout()
            self.signature = sig
            for row in self.rows:
                row.hide()
                row.setParent(None)
                row.deleteLater()
            self.rows, self.tiles = [], {}
            self.last_draw.clear()
            n = len(visible)
            cols = 1 if n <= 1 else 2 if n <= 4 else math.ceil(math.sqrt(n))
            self.layout_key = "realtime/layout" + str(n)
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
                self.rows.append(row)
            if state := self.host.prefs.value(self.layout_key):
                self.grid.restoreState(state)
        self.grid.setVisible(bool(visible))
        has_views = bool(s.views)
        self.tools.setVisible(has_views)
        self.add_pc.setVisible(has_views)
        self.add_phone.setVisible(has_views)
        self.stick_panel.setVisible(has_views and self.three.isChecked())
        self.panel.setVisible(has_views and self.metrics.isChecked())
        self.wall.setVisible(bool(visible) or self.three.isChecked())
        self.empty.setVisible(not has_views)
        self.body.setVisible(has_views)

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
        interval = 5 if self.needs_model() and not self.deferred else 12 if self.isVisible() else 90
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
                    info = "录像中 · 对焦锁定已中断" if st.get("state") == "recording" else "对焦锁定已中断"
                elif st.get("state") == "recording":
                    info = f"录像中 · {st.get('frames', 0)} 帧"
                elif st.get("state") == "ready":
                    info = "已就绪"
                elif st.get("commandResult"):
                    info = str(st["commandResult"])
            elif v.camera and s.recording and s.raw and not info:
                info = f"已写入 {v.camera.written} 帧"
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
            text = ("主 · " if key == s.reference else "") + name + "　" + v.title
            if f and not stale:
                text += f"　{rate:.0f} 帧/秒" if rate else ""
            text += ("　" + info) if info else ""
            tile.text.setText(tile.text.fontMetrics().elidedText(text, Qt.ElideRight, max(110, tile.text.width())))
            tile.text.setToolTip(text)
            tile.text.setStyleSheet("color:#91451e" if stale or v.issue else "")
        msg = ""
        if s.armed:
            count = sum(self.control.ready(d) for d in s.phones)
            msg = f"准备就绪 {count + len(s.local)}/{len(s.views)} 路"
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
            msg = f"录像中 {count}/{len(s.views)} 路" if s.raw else "仅保存运动数据"
            if s.data and s.measure:
                msg += f"　已存 {s.measure.count} 组"
            if s.raw and count < len(s.views):
                msg += "　请核对未开录或已断开的机位"
        elif self.control.started:
            msg = "停录待确认，请检查对应手机" if self.control.active.get("stop") else "手机录像中"
        elif s.views:
            msg = "监看中" if self.preview.isChecked() else "已隐藏画面"
        else:
            msg = "尚未连接"
        if self.needs_model():
            if s.engine and not s.engine.ready:
                msg += "　正在载入模型"
            elif s.last_result and now - self.last_result < 0.65:
                msg += "　" + str(s.last_result["status"])
                if self.costs:
                    msg += f"　处理 {sum(self.costs) / len(self.costs):.0f} ms"
            elif s.engine:
                msg += "　等待有效画面"
        if s.last_receipt and not s.busy:
            msg += "　已核收 %d/%d 路" % s.last_receipt
        self.state.setText(msg)
        self.state.setToolTip(msg)
        title = s.output.name if s.busy else s.notice or (s.project.name if s.project else "")
        self.notice.setText(
            self.notice.fontMetrics().elidedText(title, Qt.ElideRight, max(10, self.notice.width()))
        )
        self.notice.setToolTip(title)
        problem = s.error or self.control.link.error or self.control.warning
        if not problem and s.invalid:
            problem = "　".join(k + " " + v for k, v in s.invalid.items())
            if s.armed:
                problem = "如需三维，请在准备就绪后打开空间标定核对机位。" + problem
        if not problem:
            problem = "　".join(k + " " + v.issue for k, v in s.views.items() if v.issue)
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
        self.last_result = now
        if self.bones.isChecked():
            for key, f in frames.items():
                tile = self.tiles.get(key)
                if tile and now - f.received <= 0.32:
                    previous = tile.image.frame
                    if previous is None or f.received >= previous.received:
                        tile.image.show_frame(
                            f,
                            result["points2d"].get(key, {}),
                            result["scores"].get(key, {}),
                            result["metrics2d"].get(key, {}),
                        )
                        self.last_draw[key] = now
        if self.three.isChecked():
            if result["quality"].get("segment_changed"):
                self.sticks.center = None
            self.sticks.points = result["points3d"]
            self.sticks.message = (
                "单目估计暂无有效观测" if s.settings["mode"] == "mono" else "需要通过标定与时间检查的共同观测"
            )
            self.sticks.hint.setText("单目估计" if result["space"] == "mono" else "三维骨架")
            self.sticks.update()
        if self.metrics.isChecked():
            t = (result.get("time_s") or now) - s.origin
            paint = now - self.last_stats >= 0.08
            self.panel.add(max(0.0, t), result, s.reference, paint=paint)
            if paint:
                self.last_stats = now

    def tick(self):
        s = self.session
        if not (self.isVisible() or s.busy or s.jobs or s.owns_control):
            self.timer.stop()
            return
        now = time.perf_counter()
        if now - self.last_poll >= 0.10:
            self.last_poll = now
            try:
                s.poll()
                if self.isVisible():
                    self.discover()
                    self.sync_preview()
                self.refresh()
            except Exception as exc:
                s.error = str(exc)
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
        if self.last_result and now - self.last_result > 0.65:
            self.origin_display()
        for key, tile in self.tiles.items():
            v = s.views.get(key)
            if not v or not v.frame:
                continue
            if not model or not self.bones.isChecked() or now - self.last_draw.get(key, 0) > 0.20:
                tile.image.show_frame(v.frame)

"""Mobile capture page. Navigation only changes the preview subscription."""
from __future__ import annotations

import io
import ipaddress
import json
import time
import sys

from PySide6.QtCore import QSignalBlocker, QTimer, Qt, QVariantAnimation, QEasingCurve, QRectF, QEvent
from PySide6.QtGui import QImageReader, QPixmap, QPainter, QPainterPath
from PySide6.QtNetwork import QNetworkInterface
from PySide6.QtWidgets import QWidget, QGridLayout, QVBoxLayout, QSizePolicy, QFileDialog, QMenu, QPlainTextEdit, QProgressBar

from . import trial_group as group
from .capture_control import Coordinator, KEYS, profiles, config, recommend, camera_busy, seeking
from .capture_optics import lock_warning, optics_lines
from .capture_store import CaptureStore
from .capture_timing import Target, timing_report, visual_check
from .lab_ui import btn, box, check, choice, combo, confirm, icon, label, line, note, prompt, scroll
from .workspace import ProjectWorkspace, list_projects


def _animate():
    if sys.platform != "win32":
        return False
    import ctypes
    enabled = ctypes.c_int()
    return bool(ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0) and enabled.value)


def _networks():
    items = []
    for interface in QNetworkInterface.allInterfaces():
        if not interface.flags() & QNetworkInterface.IsUp:
            continue
        for e in interface.addressEntries():
            ip = e.ip()
            if ip.toIPv4Address() and not ip.isLoopback() and ipaddress.ip_address(ip.toString()).is_private:
                items.append((f"{interface.humanReadableName()}　{ip.toString()}", ip.toString()))
    return sorted(items, key=lambda pair: (not pair[1].startswith("192.168."), "virtual" in pair[0].lower()))


def pair_dialog(page):
    import segno

    link = page.control.link
    link.open()
    networks = _networks()
    dialog, layout = prompt(page, "添加手机", 450)
    layout.addWidget(note("电脑和手机接入同一 Wi-Fi 或热点。在手机上打开「MotionLab」，扫描下方二维码。每个码仅可配对一部手机。"))
    network = combo(networks)
    image = label("")
    image.setFixedHeight(286)
    image.setAlignment(Qt.AlignCenter)
    status = note("")
    layout.addWidget(network)
    layout.addWidget(image)
    layout.addWidget(status)
    timer = QTimer(dialog)

    def generate():
        if not networks or not link.loop:
            image.setText(link.error or ("请先连接局域网。" if not networks else "正在启用手机连接…"))
            return
        code = link.invite(network.currentData())
        buf = io.BytesIO()
        qr = segno.make(json.dumps(code, separators=(",", ":")), micro=False)
        qr.save(buf, kind="png", scale=max(1, 280 // qr.symbol_size()[0]))
        pixmap = QPixmap()
        pixmap.loadFromData(buf.getvalue())
        image.setPixmap(pixmap)
        status.setText("两分钟内有效。扫码困难可调高屏幕亮度。若连接超时，请核对网卡、局域网互访和防火墙。")

    def refresh():
        if not networks or link.error:
            generate()
        elif link.loop and not link.pair:
            if image.pixmap().isNull():
                generate()
            else:
                dialog.accept()
        elif link.pair and time.monotonic() >= link.expiry:
            generate()
    timer.timeout.connect(refresh)
    timer.start(300)
    network.currentIndexChanged.connect(generate)
    generate()
    layout.addWidget(box(btn("刷新二维码", generate, kind="flat"), None, btn("关闭", dialog.reject)))
    try:
        dialog.exec()
    finally:
        timer.stop()
        link.cancel_pairing()
        dialog.deleteLater()


def device_name(peers, d):
    p = peers.get(d, {})
    title = p.get("name") or p.get("model") or "手机"
    return f"{title} · {d[:4].upper()}"


def mode_text(c):
    if not c:
        return ""
    return f"{c.get('width','?')} × {c.get('height','?')}  ·  {c.get('fps','?')} 帧/秒"


def parameters(c, *, detailed=False):
    if not c:
        return "尚未收到参数"
    lines = [mode_text(c)]
    optics = optics_lines(c) if detailed else []
    if optics:
        lines.extend(optics)
    else:
        lines.append(f"{c.get('name', '镜头')}　{c.get('lens', '未知')}")
        if c.get("physicalLens") is not None:
            lines.append(f"物理镜头　{c['physicalLens']}")
        if c.get("focalLength") is not None:
            lines.append(f"焦距　{c['focalLength']} mm")
    for k, title, unit in (("iso", "ISO", ""), ("rotation", "旋转", "°")):
        if c.get(k) is not None:
            lines.append(f"{title}　{c[k]}{unit}")
    if isinstance(c.get("exposureNs"), (int, float)):
        lines.append(f"曝光时间　{c['exposureNs']/1e6:.2f} ms")
    if isinstance(c.get("measuredFps"), (float, int)) and c["measuredFps"] > 0:
        lines.append(f"测得帧率　{c['measuredFps']:.2f} 帧/秒")
    focus_label = "已对焦" if c.get("focusState") == "focused" else "锁定对焦"
    flags = [name for k, name in (("lockFocus", focus_label), ("lockExposure", "锁定曝光"),
                                   ("stabilize", "电子防抖"), ("audio", "录音")) if c.get(k) is True]
    if flags:
        lines.append("、".join(flags))
    if warning := lock_warning(c):
        lines.append(warning)
    if c.get("sensorTimeSource"):
        lines.append("传感器与手机时钟可比较" if c["sensorTimeSource"] == "realtime" else "传感器时钟来源未知")
    return "\n".join(lines)


class Image(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(106)
        self.pix = QPixmap()
        self.when = 0
        self.caption = ""
        self.source = None
        self.fade = QVariantAnimation(self)
        self.fade.setDuration(150)
        self.fade.setStartValue(0.)
        self.fade.setEndValue(1.)
        self.fade.setEasingCurve(QEasingCurve.OutCubic)
        self.fade.valueChanged.connect(lambda _: self.update())
        self.glyph = icon("cam", "#93938b", 28)

    def mouseReleaseEvent(self, event):
        if self.source and event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.source.open_original()

    def show_preview(self, image, caption, source=None):
        if source is not self.source:
            self.source = source
            self.when = None
            self.setCursor(Qt.PointingHandCursor if source else Qt.ArrowCursor)
            self.setToolTip("点击播放已保存的手机原片" if source else "")
        stamp, jpeg = image or (0, None)
        if self.when == stamp and caption == self.caption:
            return
        entering = self.pix.isNull() and jpeg
        self.caption, self.when = caption, stamp
        self.pix = QPixmap()
        if source:
            source.preview.load()
            self.pix = QPixmap.fromImage(source.preview.image)
        elif jpeg:
            from PySide6.QtCore import QBuffer, QIODevice
            buf = QBuffer()
            buf.setData(jpeg)
            buf.open(QIODevice.ReadOnly)
            reader = QImageReader(buf, b"JPEG")
            s = reader.size()
            if 0 < s.width() <= 2048 and 0 < s.height() <= 2048:
                self.pix = QPixmap.fromImage(reader.read())
                if entering and _animate():
                    self.fade.start()
        self.update()

    def paintEvent(self, _):
        from PySide6.QtGui import QColor
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#f3f3f0"))
            painter.drawRoundedRect(self.rect(), 9, 9)
            if self.pix.isNull():
                painter.setPen(QColor("#676762"))
                painter.drawPixmap(self.width() // 2 - 14, self.height() // 2 - 27, self.glyph.pixmap(28, 28))
                painter.drawText(self.rect().adjusted(2, 36, -2, 0), Qt.AlignCenter, self.caption)
            else:
                clip = QPainterPath()
                clip.addRoundedRect(QRectF(self.rect()), 9, 9)
                painter.setClipPath(clip)
                if self.fade.state() == QVariantAnimation.Running:
                    painter.setOpacity(self.fade.currentValue())
                size = self.pix.size().scaled(self.size(), Qt.KeepAspectRatio)
                rect = self.rect()
                rect.setSize(size)
                rect.moveCenter(self.rect().center())
                painter.setRenderHint(QPainter.SmoothPixmapTransform)
                painter.drawPixmap(rect, self.pix)


class Tile(QWidget):
    def __init__(self, page, slot, title):
        super().__init__()
        self.page, self.slot, self.title = page, slot, title
        self.picker = combo([])
        self.picker.setAccessibleName(f"{title}的手机")
        self.picker.currentIndexChanged.connect(self.selected)
        self.phone_name = label("", "status")
        self.phone_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.phone_name.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.phone_name.setMinimumHeight(32)
        self.phone_name.hide()
        self.heading = label(title, "heading")
        self.heading.setToolTip(title)
        self.heading.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.more = btn("•••", self.menu, kind="flat")
        self.more.setAccessibleName(f"{title}的设置")
        self.more.setToolTip("录像参数、识别手机与机位管理")
        self.image = Image()
        self.status = label("", "status", True)
        self.mode = label("", "muted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedHeight(4)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet("QProgressBar{background:#eeeee9;border:0;border-radius:2px;}"
                                    "QProgressBar::chunk{background:#41413c;border-radius:2px;}")
        self.progress.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addWidget(box((self.heading, 2), (self.picker, 3), (self.phone_name, 3), self.more, gap=4))
        layout.addWidget(self.image, 1)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.heading.setText(self.heading.fontMetrics().elidedText(self.title, Qt.ElideRight, self.heading.width()))

    def selected(self):
        self.page.assign(self.slot, self.picker.currentData())

    def menu(self):
        p = self.page
        d = self.picker.currentData()
        menu = QMenu(self)
        if d:
            if p.locked():
                menu.addAction("查看录像参数", lambda: p.parameters(d))
            else:
                menu.addAction("录像参数", lambda: p.settings(d))
                if p.control.can_resume(d):
                    menu.addAction("恢复相机", lambda: p.run(lambda: p.control.resume_camera(d)))
            menu.addAction("识别手机", lambda: p.control.link.send(d, type="identify"))
            menu.addAction("断开连接", lambda: p.control.link.send(d, type="disconnect")).setEnabled(not p.control.active)
            menu.addAction("取消配对", lambda: p.run(lambda: p.forget(d))).setEnabled(not p.control.active)
            if p.record and not p.record.get("read_only") and not p.control.active:
                menu.addAction("从手机导出目录补交", lambda: p.import_folder(d))
            if p.control.current(p.host.workspace) and p.control.needs_confirmation(d):
                capture = p.control.active["id"]
                menu.addAction("已在手机上停止", lambda: p.manual(d, capture))
        if len(p.tiles) > 1 and not p.locked():
            menu.addAction("移除此机位", lambda: p.run(lambda: p.reduce([self.slot])))
        if menu.actions():
            menu.exec(self.more.mapToGlobal(self.more.rect().bottomLeft()))

    def render(self, peers, d, locked, row, active):
        p = self.page
        ctl = p.control
        names = list(peers)
        if d and d not in names:
            names.append(d)
        values = [(device_name(peers, k), k) for k in names]
        if getattr(self, "values", None) != (values, d):
            self.values = (values, d)
            with QSignalBlocker(self.picker):
                self.picker.clear()
                self.picker.addItem("选择手机", "")
                for title, key in values:
                    self.picker.addItem(title, key)
                self.picker.setCurrentIndex(max(0, self.picker.findData(d)))
        self.picker.setVisible(not locked)
        self.phone_name.setVisible(locked)
        title = device_name(peers, d) if d else "未分配"
        self.phone_name.setToolTip(title)
        self.phone_name.setText(self.phone_name.fontMetrics().elidedText(title, Qt.ElideMiddle, self.phone_name.width()))
        self.more.setEnabled(bool(d or (not locked and len(p.tiles) > 1)))
        phone = ctl.phone(d) if d else None
        online = phone and phone.online
        status = phone.status if online else {}
        match = active and status.get("capture") == active["id"]
        state = status.get("state") if match else ""
        blocked = camera_busy(status)
        image = ctl.link.images.get(d) if online and ctl.preview and not blocked else None
        if image and time.monotonic() - image[0] > 2:
            image = None
        caption = "未分配手机" if not d else "手机离线" if not online else "等待预览画面" if ctl.preview else "预览已关闭"
        source = None
        if row and not active:
            image = None
            caption = "原片已保存" if row["state"] == "published" else "待核收原片"
            if (row["state"] == "published" and not p.record.get("historical")
                    and not p.host.video.editor and not p.host.busy):
                source = next((t for t in p.host.video.tiles if t.camera == self.slot and t.recording
                               and t.recording.digest == row["files"][0]["sha256"]), None)
        elif blocked:
            caption = "正在打开相机" if status.get("cameraOpening") is True else "相机已暂停"
        elif match and status.get("config", {}).get("previewGeometry") == "none":
            image = None
            caption = "当前规格无预览"
        self.image.show_preview(image, caption, source)
        self.progress.setVisible(bool(row and row["state"] == "receiving"))
        if row and row["state"] != "waiting":
            text = row["message"]
            if row["state"] == "receiving" and row["total"]:
                self.progress.setValue(int(row["received"] * 1000 / row["total"]))
                text = f"回传 {row['received']/row['total']:.0%}" + ("  ·  等待手机重连" if not online else "")
            if row["state"] == "published":
                text = "原片已校验并保存"
                if row["media"].get("warnings"):
                    text += "　请核对采集记录"
            early = any(e.get("early") and e.get("kind") == "saved" for e in row["events"])
            if early:
                text = "提前停止  ·  " + text
        elif not d:
            text = "添加或选择手机"
        elif active and d in active["terminal"] and active["terminal"][d] == "saved":
            text = "提前停止，已在手机保存" if not active["stop"] else "手机已保存，等待回传"
        elif active and ctl.needs_confirmation(d):
            text = "停录待确认，请核实手机后点「•••」确认"
        elif active and not online:
            text = "连接中断，请检查手机和网络"
        elif active and active["started"] and not match:
            text = "未能确认本次开录，请在手机上检查录像"
        elif row and not active:
            event = next((e for e in reversed(row["events"]) if e.get("kind") in ("saved", "manual", "error")), {})
            text = event.get("message") or ("已在手机保存，等待回传" if event.get("kind") == "saved" else "待核对手机原片")
        elif not online:
            text = "离线，请在同一局域网打开采集端"
        elif blocked and not (active and active["started"]):
            text = ctl.readiness_issue(d) if active else blocked
        elif active and not active["started"] and (state == "ready" or (state == "preparing" and seeking(status))):
            text = ctl.readiness_issue(d) or "已就绪"
            if text == "已就绪" and status.get("message"):
                text += "　" + str(status["message"])
        elif active:
            text = {"recording": "正在录像", "saved": "手机已保存", "error": "录制异常",
                    "starting": "正在开录", "stopping": "正在保存原片"}.get(state, "正在准备")
            if active["started"] and state == "ready":
                text = "尚未开录，请检查手机"
            if active["stop"] and state not in ("error", "saved", "stopping"):
                text = "正在确认停录"
            if state == "recording" and isinstance(status.get("frames"), int):
                text += f"　{status['frames']} 帧"
            if state == "error" or (match and status.get("message")):
                text += "　" + str(status.get("message") or "请检查手机")
        else:
            text = f"在线　电量 {status.get('battery','—')}%"
            if isinstance(status.get("free"), int):
                text += f"　可用 {status['free']/1e9:.1f} GB"
        warning = any(x in text for x in ("提前", "异常", "中断", "确认", "不符", "尚未", "失败", "未能", "暂停"))
        style = "color:#944b1f" if warning else "color:#20654a;font-weight:600" if text.startswith(("已就绪", "原片已校验")) else ""
        if style != self.status.styleSheet():
            self.status.setStyleSheet(style)
        self.status.setText(text)
        actual = (row or {}).get("meta", {}).get("config") or (status.get("config") if match else None)
        cfg = actual or p.configs.get(d)
        desc = mode_text(cfg)
        rate = row["media"].get("fps") if row else None
        if isinstance(rate, (float, int)):
            desc = f"{row['media']['width']} × {row['media']['height']}  ·  实录 {rate:.2f} 帧/秒"
        elif cfg and isinstance(cfg.get("measuredFps"), (float, int)) and cfg["measuredFps"] > 0:
            desc += f"　当前 {cfg['measuredFps']:.1f}"
        elif desc and not actual:
            desc = "请求  " + desc
        self.mode.setToolTip((parameters(actual) if actual else desc) +
                             ("\n在「••• → 录像参数」调整镜头、分辨率和帧率。" if d and not locked else ""))
        self.mode.setText(desc)
        self.mode.setVisible(bool(desc))


class CapturePage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.store = CaptureStore()
        self.control = None
        self.tiles, self.assignments, self.configs = [], {}, {}
        self.record = None
        self.plan = ()
        self.project = ""
        self.refresh_at = self.handled = 0
        self.last_published = ()
        self.refresh_pending = None
        self.chosen = set()
        self.add = btn("添加手机", lambda: self.run(lambda: pair_dialog(self)), "add")
        self.network = btn("设备管理", self.devices, kind="flat")
        self.legacy = btn("电脑摄像头与 RTSP", lambda: host.video_mode(1), kind="flat")
        self.test = btn("同步测试", self.target, kind="flat")
        self.preview = check("预览", True)
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(16)
        body = QWidget()
        body.setLayout(self.grid)
        self.empty = note("")
        self.empty.setAlignment(Qt.AlignCenter)
        self.summary = label("", "status", True)
        self.main = btn("准备录像", lambda: self.run(self.act), primary=True)
        self.main.installEventFilter(self)
        self.secondary = btn("", lambda: self.run(self.other))
        self.details = btn("采集记录", lambda: self.run(self.report), kind="flat")
        self.alert = label("", "muted", True)
        self.alert.setStyleSheet("color:#91451e")
        self.banner = label("", "status")
        self.banner.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.stop = btn("结束全部录像", lambda: self.run(self.control.stop), "stop", True)
        self.resolve = btn("核实停录", self.resolve_stops)
        self.global_bar = box((self.banner, 1), self.resolve, self.stop)
        self.global_bar.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(box(self.preview, self.test, self.legacy, None, self.network, self.add, gap=6))
        layout.addWidget(self.alert)
        layout.addWidget(self.empty)
        layout.addWidget(scroll(body), 1)
        layout.addWidget(line())
        layout.addWidget(box((self.summary, 1), self.details, self.secondary, self.main))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        try:
            self.control = Coordinator(self.store)
        except (OSError, ValueError, TypeError) as exc:
            self.summary.setText(f"采集设置读取失败。{exc}")
            self.setEnabled(False)
            return
        self.timer.start(200)
        if self.control.active:
            self.control.link.open()

    def eventFilter(self, obj, event):
        if obj is self.main and event.type() == QEvent.MouseButtonDblClick:
            # A double click on Start must not immediately activate Stop.
            return True
        return super().eventFilter(obj, event)

    def run(self, fn):
        try:
            self.control.warning = ""
            fn()
            self.refresh_at = 0
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            self.control.warning = str(exc)
            self.host.message(exc)
        self.tick()

    def showEvent(self, e):
        super().showEvent(e)
        if self.control and self.control.link.devices():
            self.control.link.open()
        self.refresh_at = 0
        self.tick()

    def hideEvent(self, e):
        super().hideEvent(e)
        if self.control:
            self.control.preview_enabled(False)

    def locked(self):
        return bool(self.control.active or self.record or self.host.has_recordings or self.host.batch or self.host.video.protected)

    def set_project(self):
        self.project = self.host.current_project
        self.plan = self.host.video.sheet.plan
        self.last_published = tuple((r.camera, r.digest) for r in self.host.video.sheet.recordings)
        self.refresh_pending = None
        self.record = None
        self.refresh_at = 0
        self.assignments, self.configs = {}, {}
        try:
            stored = json.loads(self.host.prefs.value("mobile/bindings", "{}"))
            for n, title in enumerate(self.plan, 1):
                self.assignments[n] = stored.get(title, "")
            self.configs = json.loads(self.host.prefs.value("mobile/configs", "{}"))
            self.chosen = set(json.loads(self.host.prefs.value("mobile/chosen", "[]")))
        except (TypeError, ValueError, AttributeError):
            self.assignments, self.configs = {}, {}
        for tile in self.tiles:
            self.grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.tiles = []
        for index, title in enumerate(self.plan):
            tile = Tile(self, index + 1, title)
            self.tiles.append(tile)
            self.grid.addWidget(tile, index // 2, index % 2)
        if self.control and self.host.workspace and not self.host.batch:
            try:
                self.load_record()
            except (OSError, ValueError) as exc:
                self.control.warning = str(exc)
        self.apply_lock()

    def apply_lock(self):
        if not self.control:
            return
        active = self.control.active
        frozen = bool((active and active["project"] == self.project) or
                      (self.record and not self.record.get("historical")))
        self.host.placement.canvas.setEnabled(not frozen)
        for w in (self.host.placement.minus, self.host.placement.plus, self.host.placement.range_controls,
                  self.host.placement.reset):
            if frozen:
                w.setEnabled(False)
        if not frozen:
            count = len(self.host.placement.canvas.cameras)
            self.host.placement.minus.setEnabled(count > int(self.host.placement.canvas.capture))
            self.host.placement.plus.setEnabled(count < 99)
            self.host.placement.range_controls.setEnabled(count > 0)
            self.host.placement.reset.setEnabled(True)
            self.host.placement._feedback()
        # Review and the original import/retake path stay available after stop,
        # even when one member never recorded. Publication rechecks the sheet.
        self.host.video.setEnabled(not (active and active["project"] == self.project))
        self.host.change_setup.setEnabled(not frozen and not self.host.busy)

    def pending_files(self):
        return bool(self.record and any(slot["state"] != "published" for slot in self.record["devices"].values()))

    def load_record(self):
        w = self.host.workspace
        if not w or self.host.batch:
            return
        records = self.store.list_for(w)
        self.record = records[0] if records else None
        a = self.control.active
        source = a if a and self.control.current(w) else self.record
        if source:
            self.assignments = {v: d for d, v in source["cameras"].items()}
            self.configs = source.get("data", source).get("configs", {}).copy()
        if self.record and not self.record.get("historical"):
            published = tuple(sorted((self.record["cameras"][d], s["files"][0]["sha256"])
                                     for d, s in self.record["devices"].items() if s["state"] == "published"))
            if published and published != tuple(sorted(self.last_published)):
                self.refresh_pending = w

    def reload_media(self):
        if (self.refresh_pending and self.host.workspace is self.refresh_pending
                and not self.host.busy and not self.host.video.editor):
            self.refresh_pending = None
            self.host.change_trial()

    def assign(self, slot, device):
        for n, d in list(self.assignments.items()):
            if d and d == device and n != slot:
                self.assignments[n] = ""
        self.assignments[slot] = device
        self.defaults()
        self.tick()

    def defaults(self):
        ids = [d for d in self.assignments.values() if d]
        target = recommend([self.control.phone(d).status for d in ids])
        for d, c in zip(ids, target):
            old = self.configs.get(d)
            if d not in self.chosen or not old or not any(
                    all(old.get(k) == v[k] for k in KEYS) for v in profiles(self.control.phone(d).status)):
                self.configs[d] = config(c)

    def remember(self):
        self.host.prefs.setValue("mobile/bindings", json.dumps(
            {self.plan[n-1]: d for n, d in self.assignments.items()}, ensure_ascii=False))
        self.host.prefs.setValue("mobile/configs", json.dumps(self.configs))
        self.host.prefs.setValue("mobile/chosen", json.dumps(sorted(self.chosen)))
        self.host.prefs.sync()

    def reduce(self, removed):
        w = self.host.need()
        if self.locked() or self.host.layout_dirty:
            raise ValueError("请先在机位页保存布置。")
        data = self.host.placement.value()
        data["cameras"] = [c for n, c in enumerate(data["cameras"], 1) if n not in removed]
        if not data["cameras"]:
            raise ValueError("至少保留一个机位。")
        names = "、".join(c["name"] for c in data["cameras"])
        if confirm(self, "修改本项目机位", f"仅保留{names}。本项目按这 {len(data['cameras'])} 路核收，原校准需重新核对。", "确认修改"):
            self.remember()
            group.save_layout(w, data, moved=True)
            self.host.change_trial()
            self.host.show_calibration_source(w.status())

    def forget(self, d):
        if not self.control.active and confirm(self, "取消配对", "断开设备并撤销自动连接。手机上的原片仍保留。", "取消配对"):
            self.control.link.forget(d)
            if not self.record:
                self.assignments = {n: v if v != d else "" for n, v in self.assignments.items()}
                self.remember()

    def devices(self):
        peers = self.control.link.devices()
        dialog, layout = prompt(self, "设备管理", 520)
        for d in peers:
            status = "在线" if self.control.phone(d).online else "离线"
            layout.addWidget(box((label(device_name(peers, d), wrap=True), 1), label(status, "muted"),
                                 btn("识别", lambda k=d: self.control.link.send(k, type="identify"), kind="flat"),
                                 btn("取消配对", lambda k=d: (dialog.close(), self.run(lambda: self.forget(k))), kind="flat")))
        if not peers:
            layout.addWidget(note("尚未配对。请先在手机安装「MotionLab」，再添加手机。"))
        layout.addWidget(box(btn("添加手机", lambda: (dialog.close(), self.add.click())), None, btn("关闭", dialog.close)))
        dialog.exec()

    def settings(self, d):
        caps = profiles(self.control.phone(d).status)
        if not caps:
            self.host.message("手机尚未报告录像能力，请确认相机权限和网络连接。")
            return
        dlg, layout = prompt(self, "录像参数", 460)
        before = self.configs.get(d, config(caps[0]))
        picker = combo([(f"{c.get('name', c['lens'])}　{mode_text(c)}", i) for i, c in enumerate(caps)])
        picker.setAccessibleName("镜头、分辨率与帧率")
        picker.setCurrentIndex(next((i for i, c in enumerate(caps) if all(before.get(k) == c[k] for k in KEYS)), 0))
        flags = {key: check(title, before.get(key, False)) for key, title in (
            ("lockFocus", "锁定对焦"), ("lockExposure", "锁定曝光"), ("stabilize", "视频防抖"), ("audio", "录音"))}
        # Keep deliberate choices when changing lens, never tick an unsupported lock.
        first = caps[picker.currentIndex()]
        wanted = {k: w.isChecked() for k, w in flags.items() if k == "audio" or first.get(k) is True}
        for key, control in flags.items():
            control.toggled.connect(lambda value, k=key: wanted.update({k: value}))

        def update():
            cap = caps[picker.currentIndex()]
            defaults = config(cap)
            for key, control in flags.items():
                supported = key == "audio" or cap.get(key) is True
                control.setEnabled(supported)
                with QSignalBlocker(control):
                    control.setChecked(supported and wanted.get(key, defaults[key]))
        picker.currentIndexChanged.connect(update)
        update()
        layout.addWidget(picker)
        layout.addWidget(box(*flags.values()))
        layout.addWidget(note("仅列出手机报告的模式。勾选的对焦和曝光锁定须在准备后生效，才能开录。录音需要麦克风权限。"))
        layout.addWidget(box(None, btn("取消", dlg.reject), btn("应用", dlg.accept, primary=True)))
        if dlg.exec():
            self.chosen.add(d)
            self.configs[d] = dict(config(caps[picker.currentIndex()]),
                                   **{k: w.isEnabled() and w.isChecked() for k, w in flags.items()})

    def parameters(self, d):
        row = self.record["devices"].get(d, {}) if self.record else {}
        actual = row.get("meta", {}).get("config")
        ctl = self.control
        if not actual and ctl.current(self.host.workspace) and d in ctl.active["cameras"]:
            phone = ctl.phone(d)
            capture = ctl.active["id"]
            if ((not self.record or self.record["capture"] == capture)
                    and phone.online and phone.status.get("capture") == capture):
                actual = phone.status.get("config")
        dlg, layout = prompt(self, "录像参数", 504)
        layout.addWidget(note("请求　" + mode_text(self.configs.get(d))))
        body = QPlainTextEdit()
        body.setReadOnly(True)
        body.setPlainText("手机回报\n" + parameters(actual, detailed=True))
        layout.addWidget(body, 1)
        layout.addWidget(box(None, btn("关闭", dlg.close)))
        dlg.resize(570, min(520, self.screen().availableGeometry().height() - 64))
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.show()

    def manual(self, d, capture):
        if self.control.active.get("id") != capture or not self.control.needs_confirmation(d):
            return
        a = self.control.active
        title = a["plan"][a["cameras"][d]-1] + "　" + device_name(self.control.link.devices(), d)
        if confirm(self, "核实停录", title + "\n请先在这部手机上核实本次录像已停止。确认后仍需核对原片。", "已在手机确认停录"):
            self.run(lambda: self.control.manual(d, capture))

    def resolve_stops(self):
        a = self.control.active
        for d in a.get("cameras", {}):
            if self.control.needs_confirmation(d):
                self.manual(d, a["id"])
                return

    def import_folder(self, d):
        folder = QFileDialog.getExistingDirectory(self, "选择手机导出的本次拍摄目录")
        if folder:
            from pathlib import Path
            capture = self.record["capture"]
            self.host.run_task(lambda log: self.store.import_files(capture, d, Path(folder)),
                               lambda _: self.host.change_trial())

    def target(self):
        self.clock_target = Target(self.host)
        self.clock_target.show()

    def report(self):
        rec = self.record
        if not rec:
            return
        dlg, layout = prompt(self, "采集记录", 640)
        body = QPlainTextEdit()
        body.setReadOnly(True)
        body.setPlainText(timing_report(rec))
        layout.addWidget(body)
        dlg.resize(700, 555)
        capture = rec["capture"]
        folder = self.store.evidence(self.host.need(), capture)

        def save(values, result):
            for d, pair in values.items():
                self.store.event(capture, d, kind="visual", first_ms=pair[0], last_ms=pair[1],
                                 spread_ms=result, method="manual_screen")
            body.setPlainText(timing_report(self.store.status(capture)))

        check_btn = btn("录入共同画面时码", lambda: visual_check(dlg, rec, save))
        check_btn.setEnabled(not rec.get("read_only") and len(rec["devices"]) >= 2)
        layout.addWidget(box(btn("查看时间文件", lambda: self.host.open_path(folder)), check_btn, None,
                             btn("关闭", dlg.close)))
        dlg.exec()

    def next_take(self):
        w = self.host.need()
        if self.control.active or not self.host.allow_trial_switch():
            return
        key = group.derived_name(w)
        fingerprint = group.calibration_fingerprint(w.project_dir)
        reuse = False
        if fingerprint and not w.status().calibration_pending and not group.info(w).calibration_changed:
            answer = choice(self, "沿用本次校准", "手机、机位、朝向、镜头、裁切与成像设置是否均未变动？",
                            "一致，沿用校准", "有变动或不确定")
            if not answer:
                return
            reuse = answer == 1
        if self.record:
            self.remember()

        def loaded(member):
            self.host.choose_name(member.name)
            self.host.confirmed_calibration = (member.name, fingerprint) if reuse else None
            self.host.video_mode(2)
            self.host.message("已新建　" + member.name)

        self.host.run_task(lambda log: group.derive(w, key, reuse=reuse, expected_calibration=fingerprint), loaded)

    def act(self):
        ctl = self.control
        w = self.host.need()
        if ctl.active and not ctl.current(w):
            if self.host.allow_trial_switch():
                for name in list_projects():
                    if ctl.current(ProjectWorkspace(name)):
                        self.host.choose_name(name)
                        self.host.video_mode(2)
                        return
                raise ValueError("未找到采集项目。请还原项目目录，或用顶部控制条结束本次采集。")
        elif ctl.started:
            ctl.stop()
        elif ctl.active:
            ctl.start(w)
            self.apply_lock()
        elif self.locked():
            self.next_take()
        elif not self.plan:
            from .lab_trial_view import Page
            self.host.go(Page.LAYOUT)
        else:
            if self.host.layout_dirty:
                raise ValueError("机位有未保存的变更，请先在机位页确认。")
            if group.calibration_fingerprint(w.project_dir) and not group.info(w).calibration_changed:
                response = choice(self, "核对校准", "各机位的设备、朝向、镜头和成像参数是否与校准时一致？",
                                  "一致", "变更或不确定")
                if not response:
                    return
                if response == 2:
                    group.save_layout(w, self.host.placement.value(), moved=True)
                    self.host.show_calibration_source(w.status())
                    self.host.confirmed_calibration = None
            self.remember()
            ctl.prepare(w, {d: n for n, d in self.assignments.items() if d}, self.configs.copy())
            self.apply_lock()

    def other(self):
        if self.control.active and not self.control.started:
            self.control.stop()
            self.set_project()
        elif self.record:
            capture = self.record["capture"]
            if not self.pending_files():
                self.host.video_mode(0)
                return
            for d, row in self.record["devices"].items():
                if row["state"] != "published":
                    self.control.link.send(d, type="retry", capture=capture)
            self.host.run_task(lambda log: self.store.retry(capture), lambda _: self.host.change_trial())
        else:
            self.reduce(self.missing())

    def missing(self):
        return [n for n, d in self.assignments.items() if not d or not self.control.phone(d).online]

    def tick(self):
        if not self.control:
            return
        try:
            self.control.poll()
            self.update_page()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.alert.setText(f"请核对采集状态。{exc}")
            self.alert.show()
            self.main.setEnabled(self.control.started)
            if self.control.started:
                self.main.setText("结束全部录像")
                self.global_bar.show()

    def update_page(self):
        ctl = self.control
        a = ctl.active
        visible = self.isVisible()
        active = a if a and self.host.workspace and ctl.current(self.host.workspace) else {}
        if active:
            active["project"] = self.project
        # Keep stop available while another page or a blocking analysis job owns the desktop.
        self.global_bar.setVisible(bool(a and (not visible or self.host.busy or not active)))
        self.resolve.setVisible(any(ctl.needs_confirmation(d) for d in a.get("cameras", {})))
        if a and not ctl.started:
            self.banner.setText(f"{a['project']}　正在准备手机")
            self.stop.setText("取消准备")
        if ctl.started:
            count = sum(ctl.phone(d).online and ctl.phone(d).status.get("state") == "recording"
                        and ctl.phone(d).status.get("capture") == a["id"] for d in a["cameras"])
            status = (f"停录待确认 {len(a['cameras']) - len(a['terminal'])} 台" if a["stop"]
                      else f"录像中 {count}/{len(a['cameras'])} 台")
            self.banner.setText(f"{a['project']}　{status}")
            self.stop.setText("再次请求停止" if a["stop"] else "结束全部录像")
        if self.handled != ctl.changed:
            self.handled = ctl.changed
            self.refresh_at = 0
            self.apply_lock()
        if self.project and self.host.workspace and not self.host.batch and (
                self.refresh_at == 0 or (time.monotonic() >= self.refresh_at and
                ((self.pending_files() and not self.record.get("read_only")) or active))):
            self.refresh_at = time.monotonic() + .9
            self.load_record()
            self.apply_lock()
        if self.refresh_pending:
            QTimer.singleShot(0, self.reload_media)
        if not visible:
            return
        live = bool(active or (not a and not self.locked()))
        self.preview.setVisible(live)
        self.add.setEnabled(not a)
        self.network.setEnabled(not a)
        self.legacy.setEnabled(not a)
        ctl.preview_enabled(self.preview.isChecked() and live)
        if not self.locked():
            self.defaults()
        peers = ctl.link.devices()
        if self.record:
            peers.update(self.record["data"].get("phones", {}))
        for tile in self.tiles:
            d = self.assignments.get(tile.slot, "")
            row = self.record["devices"].get(d) if self.record else None
            tile.render(peers, d, self.locked(), row, active)
        self.empty.setVisible(not self.plan)
        self.empty.setText("请先在机位页确定拍摄位置，再为每个机位选择手机。")
        message = ctl.link.error or ctl.warning or (self.record or {}).get("error", "")
        self.alert.setText(message)
        self.alert.setVisible(bool(message))
        self.details.setVisible(bool(self.record and not a))
        show_secondary = False
        self.main.setEnabled(True)
        if a and not active:
            self.summary.setText(f"「{a['project']}」有未完成的采集。")
            self.main.setText("返回采集项目")
            self.main.setEnabled(not self.host.busy)
        elif ctl.started:
            self.main.setText("再次请求停止" if active["stop"] else "结束全部录像")
            if count == len(active["cameras"]) and not active["stop"]:
                affected = [str(self.plan[n - 1]) for d, n in active["cameras"].items()
                            if lock_warning(ctl.phone(d).status.get("config"))]
                status += ("　锁定曾中断，请核对" + "、".join(affected)) if affected else "　可以做动作"
            elif not active["stop"]:
                status += "　请核对未开录机位"
            self.summary.setText(status)
        elif active:
            ready = sum(ctl.ready(d) for d in a["cameras"])
            self.summary.setText(f"已就绪 {ready}/{len(a['cameras'])} 台")
            self.secondary.setText("取消准备")
            show_secondary = True
            self.main.setText("开始全部录像")
            self.main.setEnabled(ready == len(a["cameras"]))
        elif self.record:
            count = sum(row["state"] == "published" for row in self.record["devices"].values())
            self.summary.setText("历史采集记录，当前录像已更正" if self.record.get("historical")
                                 else f"已核收 {count}/{len(self.record['devices'])} 路")
            self.secondary.setText("恢复回收" if self.pending_files() else "查看录像")
            show_secondary = not self.record.get("read_only") or not self.pending_files()
            self.main.setText("拍下一次")
        elif self.locked():
            self.summary.setText("本项目已有资料，继续拍摄将新建独立项目。")
            self.main.setText("拍下一次")
            self.main.setEnabled(not self.host.batch)
        elif not self.plan:
            self.main.setText("前往机位")
            self.summary.setText("未设置机位")
        else:
            missing = len(self.missing())
            count = len(self.plan) - missing
            show_secondary = 0 < missing < len(self.plan)
            self.secondary.setText(f"改为 {count} 个机位")
            self.summary.setText(f"已连接 {count}/{len(self.plan)} 台" if peers else "添加手机后，按画面核对机位。")
            self.main.setText("准备录像")
            self.main.setEnabled(not missing and all(self.configs.get(d) and not camera_busy(ctl.phone(d).status)
                                                     for d in self.assignments.values()))
        self.secondary.setVisible(show_secondary)

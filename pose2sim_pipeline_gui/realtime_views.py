"""MotionLab live views. The preview clock is independent of the observation clock."""

from __future__ import annotations

import json
import math
import time
from collections import deque, namedtuple

from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QMenu,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .inline_panel import present_inline
from .lab_canvas import LINKS, CurveLegend, StickView, curve_style, pen
from .lab_ui import box, btn, check, col, combo, label
from .realtime_interval import Interval
from .realtime_picker import MetricPicker, MetricTrace, availability, classify, joint_filter

_Field = namedtuple("_Field", "joint coordinate field")
_SPACE = {"2d": "二维投影", "3d": "多目三维", "mono": "单目估计"}
_GAP = {}  # A path break has no observation and is excluded from the reliability denominator.


def source_text(result, ref):
    space = result.get("space", "")
    group = result.get("quality", {}).get("group") if space == "3d" else None
    names = " + ".join(group) if group else (ref if space != "3d" else "")
    return _SPACE.get(space, space) + (f" · {names}" if names else "")


def metric_style(key):
    joint = "_".join(key.split("_")[:2]) if key.startswith(("left_", "right_")) else key.partition("_")[0]
    return curve_style(_Field(joint, "", key))


class Picture(QWidget):
    enlarged = Signal()
    focusAt = Signal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(135, 88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.layers = {
            "image": True,
            "bones": True,
            "dots": True,
            "names": False,
            "scores": False,
            "trails": False,
            "angles": False,
        }
        self.trail = deque(maxlen=20)
        self.frame = None
        self.points, self.scores, self.angles = {}, {}, {}
        self._seen, self._painted = None, None
        self.displayed = deque(maxlen=180)
        self.receipt_ms = deque(maxlen=600)
        self.paints = 0
        self.image = QImage()
        self.waiting = "等待画面"
        self.target = QRectF()
        self.marker = None
        self.panel = self._observation = self._drag = self.pending = None
        self.camera = ""
        self.boxes = {}
        self._remove_pressed = None
        self.pick = None
        self._overlay = False
        self._draw_bones = True
        self._lag = None
        self._last_points = {}
        self._press_pos = None
        self.setMouseTracking(True)
        self.click = QTimer(self)
        self.click.setSingleShot(True)
        self.click.timeout.connect(self._focus)

    def show_frame(self, frame, points=None, scores=None, angles=None):
        """Replay supplies an exact frame. Never apply live expiry or live metrics here."""
        self._draw_bones = True
        self._overlay = False
        self._lag = None
        if frame is None:
            self._observation = self._drag = self.pending = self.pick = None
            self.click.stop()
            self.boxes.clear()
            self.frame = None
            self.image = QImage()
            self.points, self.scores, self.angles = {}, {}, {}
            self.trail.clear()
            self._seen = None
            self.update()
            return
        identity = (frame.device, frame.key, points is not None)
        if identity == self._seen:
            return
        if self.frame is None or self.frame.segment != frame.segment or frame.stamp - self.frame.stamp > 0.25:
            self.trail.clear()
        self._seen = identity
        self.frame = frame
        bgr = frame.image
        self.image = QImage(bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888)
        self.points = points or {}
        self.scores, self.angles = scores or {}, angles or {}
        self.trail.append(self.points)
        self.update()

    def set_observation(self, frame, points, scores, angles):
        previous = self._observation
        if (
            not points
            or not previous
            or frame.device != previous[0].device
            or frame.segment != previous[0].segment
            or not 0 < frame.received - previous[0].received <= 0.15
        ):
            self.trail.clear()
        self._observation = (frame, points or {}, scores or {}, angles or {})
        self._seen = None
        if points:
            self.trail.append(points)

    def show_live(self, frame, bones, overlay, now):
        """Always draw the latest frame. Only a recent same-view pose can follow it."""
        if frame is None:
            self.show_frame(None)
            return
        obs = self._observation
        if obs:
            prior = obs[0]
            if (
                not obs[1]
                or prior.device != frame.device
                or prior.segment != frame.segment
                or prior.image.shape != frame.image.shape
                or prior.index > frame.index
                or not 0 <= now - prior.received <= 0.150
                or any(
                    prior.meta.get(k) != frame.meta.get(k)
                    for k in ("lens", "physicalLens", "physicalId", "crop", "rotation", "mirror", "zoomRatio")
                )
            ):
                self.trail.clear()
                self._observation = obs = None
        identity = (frame.device, frame.key, bool(bones), bool(overlay), obs[0].key if obs else None)
        if identity == self._seen:
            return
        self._seen = identity
        if frame is not self.frame:
            self.frame = frame
            bgr = frame.image
            self.image = QImage(bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888)
        self._overlay = bool(overlay)
        self._draw_bones = bool(bones)
        self.points, self.scores, self.angles = obs[1:] if obs else ({}, {}, {})
        self._lag = (
            max(0, round((frame.received - obs[0].received) * 1000))
            if obs and obs[0].key != frame.key
            else None
        )
        self.update()

    def _targeting(self):
        return self.panel is not None and self.panel.targeting

    def _hit(self, pos):
        return next((k for k in reversed(self.boxes) if self.boxes[k].contains(pos)), None)

    def _over_remove(self, key, pos):
        rect = self.boxes[key]
        return rect.right() - pos.x() <= min(24, rect.width() * 0.16)

    def _joint(self, pos):
        distances = [
            ((p - pos).manhattanLength(), k)
            for k, p in self._last_points.items()
            if k in self.points and joint_filter(k)
        ]
        distance, key = min(distances, default=(math.inf, None))
        return key if distance <= 18 else None

    def mouseDoubleClickEvent(self, event):
        self.click.stop()
        self.pending = None
        if self._targeting() or self._hit(event.position()) or event.button() != Qt.LeftButton:
            return
        self.enlarged.emit()

    def contextMenuEvent(self, event):
        key = self._hit(event.pos())
        if not key or not self._showing_boxes():
            return super().contextMenuEvent(event)
        self.click.stop()
        panel = self.panel
        menu = QMenu(self)
        menu.addAction("添加或更换读数", lambda: panel.choose(target=self.camera))
        menu.addAction("选择该部位的读数", lambda: panel.choose(key, target=self.camera))
        menu.addAction("从画面移除", lambda: panel.remove_overlay(self.camera, key))
        menu.addAction("恢复跟随指标", lambda: panel.customize(self.camera, None))
        menu.addSeparator()
        size = menu.addMenu("读数框大小")
        for caption, factor in (("小", 0.85), ("标准", 1.0), ("大", 1.35), ("特大", 1.75)):
            action = size.addAction(caption)
            action.setCheckable(True)
            action.setChecked(panel.sizes.get((self.camera, key), 1.0) == factor)
            action.triggered.connect(
                lambda checked=False, s=factor: panel.resize_readout(self.camera, key, s)
            )
        menu.addAction("恢复默认位置", lambda: panel.reset_one(self.camera, key))
        menu.addAction("恢复全部读数框的位置和大小", panel.reset_positions)
        menu.addAction("隐藏画面读数", lambda: panel.overlay.setChecked(False))
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.popup(event.globalPos())

    def mousePressEvent(self, event):
        self.click.stop()
        self.pending = self.pick = self._remove_pressed = None
        if self._targeting():
            self.pick = self._joint(event.position()) if event.button() == Qt.LeftButton else None
            return
        if event.button() == Qt.LeftButton and (key := self._hit(event.position())):
            if self._over_remove(key, event.position()):
                self._remove_pressed = key
                return
            self._press_pos = event.position()
            self._drag = key, event.position() - self.boxes[key].topLeft()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if (
            event.button() == Qt.LeftButton
            and self.frame
            and self.layers["image"]
            and self.target.contains(event.position())
        ):
            o = event.position() - self.target.topLeft()
            self.pending = (
                o.x() / self.target.width(),
                o.y() / self.target.height(),
                time.monotonic(),
                self.frame.segment,
            )

    def mouseMoveEvent(self, event):
        if self._drag:
            if self._press_pos is not None and (event.position() - self._press_pos).manhattanLength() < QApplication.startDragDistance():
                return
            self._press_pos = None
            self._move_box(event.position())
        elif self._targeting():
            self.setCursor(Qt.PointingHandCursor if self._joint(event.position()) else Qt.CrossCursor)
        elif key := self._hit(event.position()):
            self.setCursor(Qt.PointingHandCursor if self._over_remove(key, event.position()) else Qt.OpenHandCursor)
        else:
            self.unsetCursor()
            if self.pending:
                x, y = self.pending[:2]
                start = self.target.topLeft() + QPointF(x * self.target.width(), y * self.target.height())
                if (event.position() - start).manhattanLength() > QApplication.startDragDistance():
                    self.pending = None

    def _move_box(self, pos):
        key, offset = self._drag
        if key not in self.boxes:
            return
        box = self.boxes[key]
        p = pos - offset
        x = min(1.0, max(0.0, (p.x() - 4) / max(1.0, self.width() - box.width() - 8)))
        y = min(1.0, max(0.0, (p.y() - 4) / max(1.0, self.height() - box.height() - 8)))
        self.panel.positions[(self.camera, key)] = x, y
        self.update()

    def mouseReleaseEvent(self, event):
        if self._remove_pressed:
            key, self._remove_pressed = self._remove_pressed, None
            if (self._showing_boxes() and self._hit(event.position()) == key and
                    self._over_remove(key, event.position()) and event.button() == Qt.LeftButton):
                self.panel.remove_overlay(self.camera, key)
            return
        if self._drag:
            key = self._drag[0]
            click = self._press_pos is not None and (
                event.position() - self._press_pos).manhattanLength() < QApplication.startDragDistance()
            if not click:
                self._move_box(event.position())
            self._drag = None
            self._press_pos = None
            self.unsetCursor()
            if click and self._showing_boxes() and event.button() == Qt.LeftButton:
                self.panel.choose(key, target=self.camera)
            elif not click:
                self.panel.remember()
            return
        if self._targeting():
            self.panel.pick_joint(self.pick, self.camera)
            self.pick = None
            self.unsetCursor()
            return
        if self.pending:
            self.lock = time.monotonic() - self.pending[2] >= 0.5
            self.click.start(0 if self.lock else QApplication.doubleClickInterval())

    def _focus(self):
        if (
            self.pending
            and self.frame
            and self.frame.segment == self.pending[3]
            and self.layers["image"]
            and not self._targeting()
        ):
            self.focusAt.emit(*self.pending[:2], self.lock)
        self.pending = None

    def _showing_boxes(self):
        panel = self.panel
        return bool(
            self._overlay
            and panel
            and panel.show_readouts
            and not self._targeting()
            and (panel.space not in ("3d", "mono") or self.camera == panel.reference)
        )

    def update_editor(self):
        self.edit_readouts.setVisible(
            self.panel.show_readouts and not self._targeting()
            and (self.panel.space not in ("3d", "mono") or self.camera == self.panel.reference)
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "edit_readouts"):
            narrow = self.width() < 210
            self.edit_readouts.setText("" if narrow else "读数")
            self.edit_readouts.setFixedWidth(28 if narrow else 60)

    def _readout_text(self, key):
        panel = self.panel
        if panel.space in ("3d", "mono"):
            values = panel.primary if self._observation else {}
        else:
            values = self.angles if self.camera != panel.reference or not panel._expired else {}
        name, unit = panel.definitions[key]
        value = values.get(key)
        return name, _formatted(value, unit, 2 if unit.startswith("m") else 1)

    def event(self, event):
        if event.type() == QEvent.ToolTip and (key := self._hit(event.pos())) and self._showing_boxes():
            text = self.panel.source if self.panel.space in ("3d", "mono") else f"二维投影 · {self.camera}"
            if self._lag is not None:
                text += f"\n两帧收帧时间相差 {self._lag} 毫秒"
            text += "\n点击选择同部位读数，拖动移位，右键调整大小或恢复跟随"
            QToolTip.showText(event.globalPos(), text, self, self.boxes[key].toRect())
            return True
        return super().event(event)

    def _readouts(self, p):
        panel = self.panel
        title_font = QFont(p.font())
        title_font.setPixelSize(14)
        value_font = QFont("Segoe UI")
        value_font.setPixelSize(19)
        value_font.setWeight(QFont.DemiBold)
        titles, numbers = QFontMetricsF(title_font), QFontMetricsF(value_font)
        cards = []
        available = self.width() - 8
        base = max(0.78, min(1.0, self.width() / 396, self.height() / 214))
        for key in panel.overlay_keys(self.camera):
            name, text = self._readout_text(key)
            unit = panel.definitions[key][1]
            # Reserve digits at a stable width. Wrap between label and value,
            # never truncate a joint, side, sign or measurement unit.
            reserve = "180.0°" if unit == "°" else f"−000.0 {unit}"
            tw = math.ceil(titles.horizontalAdvance(name))
            vw = math.ceil(max(numbers.horizontalAdvance(x) for x in (reserve, text)))
            one_line = tw + vw + 30
            stacked = one_line > 226
            w = (max(tw, vw) + 20 if stacked else one_line) + 24
            h = 52 if stacked else 34
            scale = min(panel.sizes.get((self.camera, key), 1.0) * base, available / w)
            cards.append((key, name, text, stacked, w, h, scale))

        gap = 4 if self.height() < 180 else 6
        room = self.height() - 10 - (len(cards) - 1) * gap
        total = sum(h * s for *_, h, s in cards)
        fit = min(1.0, room / max(1.0, total))
        top = 5
        for key, name, text, stacked, w, h, scale in cards:
            scale *= fit
            width, height = w * scale, h * scale
            where = panel.positions.get((self.camera, key))
            if where:
                x, y = 4 + where[0] * (available - width), 4 + where[1] * (self.height() - height - 8)
            else:
                x, y = min(8.0, self.width() - width - 4), top
            top += height + gap
            self.boxes[key] = QRectF(x, y, width, height)
            p.save()
            p.translate(x, y)
            p.scale(scale, scale)
            r = QRectF(0, 0, w, h)
            p.setPen(pen("#3820201f", 1))
            p.setBrush(QColor("#edffffff"))
            p.drawRoundedRect(r, 7, 7)
            p.setPen(QColor("#64645e"))
            p.drawText(QRectF(w - 26, 0, 22, h), Qt.AlignCenter, "×")
            r.adjust(0, 0, -24, 0)
            p.setFont(title_font)
            p.setPen(QColor("#42433e"))
            p.drawText(
                r.adjusted(10, 3 if stacked else 0, -10, -28 if stacked else 0),
                Qt.AlignVCenter | (Qt.AlignHCenter if stacked else Qt.AlignLeft),
                name,
            )
            p.setFont(value_font)
            p.setPen(QColor("#171814"))
            p.drawText(
                r.adjusted(10, 19 if stacked else 0, -10, -2 if stacked else 0),
                Qt.AlignVCenter | (Qt.AlignHCenter if stacked else Qt.AlignRight),
                text,
            )
            p.restore()

    def paintEvent(self, event):
        self.boxes.clear()
        self._last_points.clear()
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), 9, 9)
            p.fillPath(path, QColor("#f0f0ed"))
            p.setClipPath(path)
            if self.image.isNull():
                p.setPen(QColor("#676762"))
                p.drawText(self.rect().adjusted(9, 7, -9, -7), Qt.AlignCenter | Qt.TextWordWrap, self.waiting)
                return
            w, h = self.image.width(), self.image.height()
            k = min(self.width() / w, self.height() / h)
            x, y = (self.width() - w * k) / 2, (self.height() - h * k) / 2
            self.target = QRectF(x, y, w * k, h * k)
            if self.layers["image"]:
                p.drawImage(self.target, self.image)
            if self.layers["image"] and self._painted != (self.frame.device, self.frame.key):
                self._painted = self.frame.device, self.frame.key
                self.displayed.append(time.perf_counter())
                self.receipt_ms.append((self.displayed[-1] - self.frame.received) * 1000)
                self.paints += 1

            def point(xy):
                return QPointF(x + k * xy[0], y + k * xy[1])

            p.save()
            p.setClipRect(self.target, Qt.IntersectClip)
            pts = (
                {key: point(v) for key, v in self.points.items() if 0 <= v[0] < w and 0 <= v[1] < h}
                if self._draw_bones or self._targeting()
                else {}
            )
            self._last_points.update(pts)
            if self.layers["trails"] and self._draw_bones:
                p.setPen(pen("#d29942", 2))
                for a, b in zip(self.trail, list(self.trail)[1:]):
                    for key in ("LWrist", "RWrist", "LAnkle", "RAnkle", "Hip"):
                        if key in a and key in b:
                            p.drawLine(point(a[key]), point(b[key]))
            if self.layers["bones"] or self._targeting():
                for color, width in (("#aa151716", 4.6), ("#fafaf5", 2.1)):
                    p.setPen(pen(color, width))
                    for a, b in LINKS:
                        if a in pts and b in pts:
                            p.drawLine(pts[a], pts[b])
            for key, pt in pts.items():
                if self._targeting():
                    if joint_filter(key):
                        p.setBrush(QColor("#dfb253"))
                        p.setPen(pen("#242420", 1.4))
                        p.drawEllipse(pt, 6, 6)
                    continue
                if self.layers["dots"]:
                    p.setBrush(QColor("#d99a36" if key.startswith("R") else "#a8e1d1"))
                    p.setPen(pen("#22221f", 1.1))
                    p.drawEllipse(pt, 3.4, 3.4)
                text = [key] if self.layers["names"] else []
                if self.layers["scores"] and key in self.scores:
                    text.append(f"{self.scores[key]:.2f}")
                if self.layers["angles"] and key.startswith(("L", "R")):
                    name = ("left_" if key.startswith("L") else "right_") + key[1:].lower() + "_deg"
                    angle = self.angles.get(name)
                    if angle is not None:
                        text.append(f"{angle:.0f}°")
                if text:
                    caption = " ".join(text)
                    r = QRectF(pt.x() + 6, pt.y() - 11, p.fontMetrics().horizontalAdvance(caption) + 8, 21)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor("#cf1e201e"))
                    p.drawRoundedRect(r, 4, 4)
                    p.setPen(Qt.white)
                    p.drawText(r, Qt.AlignCenter, caption)
            if self.marker and time.monotonic() < self.marker[2]:
                px, py = self.marker[:2]
                p.setBrush(Qt.NoBrush)
                p.setPen(pen("#e7b653", 2))
                p.drawRect(QRectF(x + px * w * k - 18, y + py * h * k - 18, 36, 36))
            p.restore()
            if self._showing_boxes():
                self._readouts(p)


class Skeleton(StickView):
    def __init__(self, *, replay=False):
        super().__init__()
        from .realtime_rig import DisplayRig
        from .realtime_muscle import Queue
        self.rig = DisplayRig()
        self.frames = Queue(replay)
        self._worker = None
        self._unavailable_muscle = False
        self._last_input = 0.
        self._last_complete = 0.
        self._review_index = None
        self._muscle_tick = QTimer(self, interval=16)
        self._muscle_tick.timeout.connect(self._consume)
        self.muscles = check("肌肉（实验）")
        self.muscles.setToolTip("按当前姿态显示肌肉图谱，颜色不表示用力大小。计算较慢或关键部位缺测时显示骨骼。")
        self.muscles.setAccessibleDescription(self.muscles.toolTip())
        self.muscles.toggled.connect(self._toggle_muscle)
        paper = self.palette()
        paper.setColor(self.backgroundRole(), Qt.white)
        self.setPalette(paper)
        self.setAutoFillBackground(True)
        self.mode = "bones"
        self.pose = self.surface = self._loading = None
        self._failed = False
        self._bones = None
        self._line_basis = None
        self.follow_hip = False  # DisplayRig already follows the pelvis in the viewing plane.
        self._ready = QTimer(self)
        self._ready.setInterval(60)
        self._ready.timeout.connect(self._check_assets)
        self._graphics_ready = QTimer(self)
        self._graphics_ready.setSingleShot(True)
        self._graphics_ready.timeout.connect(self._check_context)
        self.missing_note = label("", "muted")
        self.missing_note.setParent(self)
        self.missing_note.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.missing_note.setStyleSheet("color:#555650; background:#f1f1ed; padding:3px 6px")
        self.missing_note.hide()
        self.pan = QPointF()
        self.origin = None
        self.show_ground = False
        self.axes = True

    @property
    def points(self):
        return self._points

    @points.setter
    def points(self, points):
        self._points = points
        if hasattr(self, "rig"):
            self.set_result({"points3d": points, "space": "3d"})

    def set_result(self, result, *, index=None, playing=False):
        self._points = result.get("points3d", {})
        if self._points:
            try:
                self.pose = self.rig.solve(result)
                # A damaged historical sample must also be safe for the line fallback.
                self._points = {key: tuple(v) for key, v in self.rig.observed.items()}
            except (ValueError, ArithmeticError, AttributeError, TypeError, IndexError):
                self.pose = None
                self._points = {}
                self.rig.reset()
        else:
            self.pose = None
            self.rig.reset()
        now = time.monotonic()
        self._last_input = now
        jumped = index is not None and self._review_index is not None and index != self._review_index+1
        self._review_index = index
        if self.muscles.isChecked() and self.mode == "bones":
            ticket = self.frames.observe(self.pose, now, playing, jumped)
            if ticket and self.isVisible():
                self._submit(ticket)
            if self.surface is not None:
                self.surface.packet = self.frames.pair
        self._sync()

    def pause_playback(self):
        was_playing = self.frames.playing
        self.frames.playing = False
        if was_playing and self.frames.ticket and self.isVisible():
            self._submit(self.frames.ticket)
        if self._worker is not None:
            self._consume()

    def _toggle_muscle(self, checked):
        self._unavailable_muscle = False
        if checked and self.pose and self.isVisible():
            ticket = self.frames.observe(self.pose, self._last_input)
            if ticket:
                self._submit(ticket)
        elif not checked:
            self._stop_muscle()
        self._sync()

    def _submit(self, ticket):
        if self._unavailable_muscle or self._failed or QApplication.platformName() != "windows":
            return
        if self._worker is None:
            from .realtime_muscle import Worker
            self._worker = Worker()
            self.destroyed.connect(self._worker.close)
            QApplication.instance().aboutToQuit.connect(self._worker.close)
            self._worker.start()
            self._muscle_tick.start()
        self._last_complete = ticket.stamp
        self._worker.submit(ticket)

    def _stop_muscle(self):
        self._muscle_tick.stop()
        self.frames.reset()
        if self.surface is not None:
            self.surface.packet = None
        if self._worker is not None:
            worker, self._worker = self._worker, None
            self.destroyed.disconnect(worker.close)
            QApplication.instance().aboutToQuit.disconnect(worker.close)
            worker.close()

    def _consume(self):
        worker = self._worker
        if worker is None:
            return
        now = time.monotonic()
        busy = worker.busy_since
        if (worker.failed or not worker.is_alive() or
                (worker.geometry is None and now-worker.started_at > 30) or
                (busy and now-busy > 5)):
            self._unavailable_muscle = True
            self._stop_muscle()
            self._sync()
            return
        if not self.frames.replay and now-self._last_complete > 1:
            self._stop_muscle()
            self._sync()
            return
        pair = self.frames.poll(worker, now)
        if self.surface is not None and (self.surface.packet is not pair or
                (self.pose and hasattr(self, "model_note") and self.model_note.text() != self._muscle_note())):
            self.surface.packet = pair
            self._sync()

    def _muscle_note(self):
        if self._unavailable_muscle:
            return "肌肉模型不可用，已显示骨骼"
        if self.frames.pair is not None:
            return ""
        if self.frames.ticket is None:
            return ""  # The view already identifies the missing body parts.
        if self.frames.invalid:
            return "本帧无法匹配肌肉图谱，已显示骨骼"
        if self.frames.slow:
            return "肌肉更新较慢，已显示骨骼"
        if self._worker is None:
            return "等待连续完整的姿态"
        if self._worker.geometry is None:
            return "正在载入肌肉图谱…"
        return "" if self.frames.replay else "正在更新肌肉，暂时显示骨骼"

    def _load(self):
        from concurrent.futures import ThreadPoolExecutor
        from .realtime_surfaces import bones
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Display surface")
        self._loading = worker.submit(bones)
        worker.shutdown(wait=False)
        self._ready.start()

    def _check_assets(self):
        if not self._loading.done():
            return
        self._ready.stop()
        try:
            self._bones = self._loading.result()
        except Exception:
            self._unavailable()
            return
        self._sync()

    def _unavailable(self):
        self._failed = True
        self._stop_muscle()
        self._sync()

    def _sync(self):
        msg = ""
        active = self.mode != "lines" and self.pose is not None
        if active and self._loading is None and not self._failed:
            if QApplication.platformName() == "windows":
                self._load()
            else:
                self._failed = True
        if active and self._failed:
            msg, active = "模型不可用，已显示线段", False
        elif active and self._bones is None:
            msg, active = "正在加载模型…", False
        elif self.points and self.mode != "lines" and not self.pose:
            msg = "躯干观测不足，已显示线段"
        if active and self.surface is None:
            try:
                from .realtime_surface_view import SurfaceView
                self.surface = SurfaceView(self)
                self.surface.setGeometry(self.rect())
                self.surface.failed.connect(self._unavailable)
            except (ImportError, RuntimeError, OSError):
                self._unavailable()
                return
        if self.surface is not None:
            self.surface.pose = self.pose
            self.surface.parts = self._bones
            self.surface.packet = self.frames.pair if active else None
            self.surface.setVisible(active)
            if active:
                if not self.surface.isValid() and not self._graphics_ready.isActive():
                    self._graphics_ready.start(700)
                self.hits.clear()
        visible_pose = self.frames.pair[0].pose if self.frames.pair else self.pose
        if active and visible_pose.missing:
            text = "足尖缺测" if set(visible_pose.missing) == {"足尖"} else "部分部位缺测"
            if self.missing_note.text() != text or self.missing_note.isHidden():
                self.missing_note.setText(text)
                self.missing_note.adjustSize()
                self._place_note()
                self.missing_note.show()
                self.missing_note.raise_()
        else:
            self.missing_note.hide()
        if hasattr(self, "model_note"):
            self.muscles.setVisible(self.mode == "bones")
            self.muscles.setEnabled(not self._failed)
            if active and self.muscles.isChecked():
                msg = self._muscle_note()
            source = ""
            if self.pose:
                source = "单目估计，位置相对双髋。" if self.pose.space == "mono" else "多机三维。"
            note = source + "骨骼仅示意姿态。切换显示不改变原始观测和读数。"
            if self.pose and "足尖" in self.pose.missing:
                note += "足尖缺测，足向由脚跟与脚踝粗略估计。"
            self.style_picker.setToolTip(note)
            self.setToolTip(note if self.points else "")
            self.model_note.setText(msg)
            self.model_note.setVisible(bool(msg))
        self.update()

    def _check_context(self):
        if self.surface is not None and self.surface.isVisible() and not self.surface.isValid():
            self._unavailable()

    def showEvent(self, event):
        super().showEvent(event)
        if self.surface is not None and not self.surface.isHidden():
            self._graphics_ready.start(700)
        if self.frames.replay and self.muscles.isChecked() and self.pose:
            self._toggle_muscle(True)

    def hideEvent(self, event):
        self._stop_muscle()
        super().hideEvent(event)

    def set_mode(self, key):
        if key not in {"lines","bones"}:
            raise ValueError("未知三维显示方式")
        self.mode = key
        if key == "lines" and self.muscles.isChecked():
            self.muscles.setChecked(False)
        if hasattr(self, "style_picker") and self.style_picker.currentData() != key:
            self.style_picker.setCurrentIndex(self.style_picker.findData(key))
            return
        self._sync()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.surface is not None:
            self.surface.setGeometry(self.rect())
        self._place_note()

    def _place_note(self):
        self.missing_note.move(self.width()-self.missing_note.width()-6, self.height()-self.missing_note.height()-6)

    def rotation(self):
        camera = super().rotation()
        return camera if self._line_basis is None else camera @ self._line_basis

    def paintEvent(self, event):
        if self.surface is not None and not self.surface.isHidden():
            return
        # Present the same orientation when the field vertical has not been established.
        ground, axes = self.show_ground, self.axes
        try:
            if self.pose is None or not self.pose.floor:
                self.show_ground = self.axes = False
            if self.pose is None:
                self.center = None
                return super().paintEvent(event)
            self._line_basis = self.pose.view
            self.center = self.pose.center + self.pose.view[1]*.05*self.pose.size
            self.height_m = 2.1*self.pose.size
            super().paintEvent(event)
        finally:
            self._line_basis = None
            self.show_ground, self.axes = ground, axes

    def update(self, *args):
        super().update(*args)
        surface = getattr(self, "surface", None)
        if surface is not None and not surface.isHidden():
            surface.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.origin = event.position() - self.pan
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            self.pan = event.position() - self.origin
            self.update()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.origin = None
        super().mouseReleaseEvent(event)

    def reset_view(self):
        self.pan = QPointF()
        self.center = None
        super().reset_view()

    def direction(self, angle):
        self.reset_view()
        self.yaw, self.pitch = angle

    def panel(self):
        menu = QMenu(self)
        for name, angle in (("正面", (0, 0)), ("侧面", (math.pi / 2, 0)), ("俯视", (0, -math.pi / 2))):
            menu.addAction(name, lambda checked=False, a=angle: self.direction(a))
        menu.addAction("复位", self.reset_view)
        for key, caption in [("axes", "坐标轴"), ("show_ground", "地面网格")]:
            action = menu.addAction(caption)
            action.setCheckable(True)
            action.setChecked(getattr(self, key))
            action.toggled.connect(lambda value, k=key: (setattr(self, k, value), self.update()))
        button = btn("视角", None, kind="flat")
        button.setMenu(menu)
        self.style_picker = combo([("骨骼", "bones"), ("线段", "lines")])
        self.style_picker.setMinimumContentsLength(3)
        self.style_picker.setFixedWidth(85)
        self.style_picker.setToolTip("骨骼仅示意姿态。切换显示不改变原始观测和读数。")
        self.style_picker.currentIndexChanged.connect(lambda _: self.set_mode(self.style_picker.currentData()))
        self.model_note = label("", "muted")
        self.model_note.hide()
        return col(box(self.style_picker, self.muscles, None, button, gap=5), (self, 1), self.model_note, gap=3)


def _formatted(value, unit, digits):
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}" + ("" if unit == "°" else " ") + unit


class MetricPanel(QWidget):
    overlayChanged = Signal()
    GAP = _GAP

    def __init__(self):
        super().__init__()
        from .realtime_metrics import METRICS

        self.definitions = METRICS
        self.keys = ["left_knee_deg", "right_knee_deg"]
        self.overrides = {}
        self.stats = {}
        self.measuring = False
        self.measured = {}
        self.positions = {}
        self.sizes = {}
        self.reference, self.space = "", ""
        self.quality = {}
        self.intended_space = ""
        self.aside = False
        self.numbers = None
        self.with_readings = False
        self.primary = {}
        self.prefs = self.picker = None
        self._review_picture = None
        self.targeting = self._live = self._active = False
        self._visible = None
        self._layout_signature = None
        self._expired = False
        self.last_plot = 0.0
        self.pending_plot = QTimer(self)
        self.pending_plot.setSingleShot(True)
        self.pending_plot.setTimerType(Qt.PreciseTimer)
        self.pending_plot.timeout.connect(self.refresh)
        self.rows = deque(maxlen=5400)
        self.scope = None
        self.graph = MetricTrace()
        self.graph.include_zero = False
        self.graph.setMinimumHeight(80)
        self.window = combo([("最近 3 秒", 3), ("最近 10 秒", 10), ("最近 30 秒", 30), ("最近 60 秒", 60)])
        self.window.setCurrentIndex(1)
        self.window.setFixedWidth(112)
        self.window.setAccessibleName("曲线与统计时段")
        self.window.setToolTip("选择曲线时段。单独测量时只调整曲线。")
        self.readings = []
        self.extents = []
        self.cells = []
        self.source = ""
        for i in range(3):
            field = btn("", lambda n=i: self._inspect(n), kind="flat")
            value = label("—", "number")
            value.setStyleSheet("font-size:18px;font-weight:600")
            field.installEventFilter(self)
            value.installEventFilter(self)
            self.readings.append((field, value))
            extent = label("", "status")
            extent.setStyleSheet("font:13px 'Microsoft YaHei UI';color:#54554f;")
            self.extents.append(extent)
            self.cells.append(col(box(field, value, None, gap=3), extent, gap=0))
        self.pick_hint = label("点选高亮关节")
        self.pick_hint.hide()
        self.overlay = check("画面读数", True)
        self.overlay.hide()
        self.select = btn("选择指标", self.choose, "add")
        self.window.currentIndexChanged.connect(self.changed)
        self.plot = check("曲线", True)
        self.chart_button = btn("", lambda: self.choose(target="chart"), "tune", kind="flat")
        self.chart_button.setFixedWidth(29)
        self.chart_button.setStyleSheet("padding:2px")
        self.chart_button.setToolTip("独立选择曲线或恢复跟随指标")
        self.chart_button.setAccessibleName("选择曲线")
        self.chart_button.hide()
        self.measure = btn("测量范围", self.measure_interval, kind="flat")
        self.measure.setFixedWidth(71)
        self.measure.setStyleSheet("padding:4px 5px")
        self.measure.hide()
        self.chart_legend = CurveLegend()
        self.chart_legend.hide()
        self.plot.toggled.connect(self.graph.setVisible)
        self.plot.toggled.connect(self.chart_button.setEnabled)
        self.plot.toggled.connect(self.changed)
        self.overlay.toggled.connect(self.changed)
        self.graph.rangeChanged.connect(self._manual_range)
        self.custom_window = None
        self.legend = box(self.pick_hint, *self.cells, None, gap=8)
        self.controls = box(None, self.overlay, self.plot, self.chart_button, self.window, self.measure, self.select, gap=5)
        self.bar = box((self.legend, 1), self.controls, gap=4)
        self.bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.bar)
        layout.addWidget(self.chart_legend)
        layout.addWidget(self.graph, 1)
        self.refresh()

    def configure(self, prefs):
        """Only remember layout preferences. No images, measurements or device IDs."""
        self._live = self._active = True
        self.overlay.show()
        try:
            state = json.loads(prefs.value("realtime/readouts", "{}"))
            if not isinstance(state, dict):
                raise TypeError
            keys = list(dict.fromkeys(k for k in state.get("keys", []) if k in self.definitions))
            self.keys = keys[:3] if keys or state.get("keys") == [] else self.keys
            overrides = state.get("overrides")
            if isinstance(overrides, dict):
                for target, selected in overrides.items():
                    if target != "chart" and not (target.startswith("cam") and target[3:].isdigit()):
                        continue
                    if not isinstance(selected, list) or not all(isinstance(k, str) and k in self.definitions for k in selected):
                        continue
                    if target == "chart" and len({self.definitions[k][1] for k in selected}) != 1:
                        continue
                    self.overrides[target] = list(dict.fromkeys(selected))[:3]
            for name, key, x, y in state.get("positions", []):
                if (
                    isinstance(name, str)
                    and key in self.definitions
                    and isinstance(x, (int, float))
                    and isinstance(y, (int, float))
                    and 0 <= x <= 1
                    and 0 <= y <= 1
                ):
                    self.positions[(name, key)] = (x, y)
            for name, key, size in state.get("sizes", []):
                if isinstance(name, str) and key in self.definitions and size in (0.85, 1.0, 1.35, 1.75):
                    self.sizes[name, key] = float(size)
            for control, field in ((self.overlay, "overlay"), (self.plot, "plot")):
                control.setChecked(state.get(field) is not False)
            index = self.window.findData(state.get("window", 10))
            if index >= 0:
                self.window.setCurrentIndex(index)
        except (KeyError, TypeError, ValueError):
            pass
        self.prefs = prefs
        self.refresh()

    def remember(self):
        if self.prefs is not None:
            values = {
                "keys": self.keys,
                "overrides": self.overrides,
                "positions": [(name, key, x, y) for (name, key), (x, y) in self.positions.items()],
                "sizes": [(name, key, size) for (name, key), size in self.sizes.items()],
                "window": self.window.currentData(),
                "overlay": self.overlay.isChecked(),
                "explicit_overlay": self.with_readings and self.overlay.isChecked(),
                "plot": self.plot.isChecked(),
            }
            self.prefs.setValue("realtime/readouts", json.dumps(values))

    def use_readings(self):
        self.with_readings = True
        self.chart_button.show()
        for index, cell in enumerate(self.cells):
            cell.setObjectName("metricTag")
            cell.setStyleSheet("QWidget#metricTag{background:#f6f6f3;border-radius:8px;}")
            cell.layout().setContentsMargins(6, 0, 5, 0)
            remove = btn("×", lambda i=index: self._remove_index(i), kind="flat")
            remove.setStyleSheet("font-size:17px;color:#6d6e68;padding:0;")
            remove.setFixedWidth(24)
            remove.setAccessibleName("移除本项指标")
            cell.layout().itemAt(0).widget().layout().insertWidget(2, remove)
        try:
            on = json.loads(self.prefs.value("realtime/readouts", "{}")).get("explicit_overlay") is True
        except (ValueError, AttributeError, TypeError):
            on = False
        with QSignalBlocker(self.overlay):
            self.overlay.setChecked(on)

    def _remove_index(self, index):
        if index < len(self.keys):
            self.remove_metric(self.keys[index])

    def set_aside(self, enabled):
        self.aside = enabled
        self._layout_signature = None
        self.select.setVisible(not enabled or self.targeting)
        self.legend.setVisible(not enabled or self.targeting)
        self.refresh()
        self.overlayChanged.emit()

    def changed(self, *_):
        self.custom_window = None
        self.remember()
        self.refresh()
        self.overlayChanged.emit()

    def _manual_range(self, window):
        self.custom_window = window
        self.refresh()

    def set_reference(self, key):
        if key != self.reference:
            self.reference = key
            self.clear()
            self.overlayChanged.emit()

    def bind_picture(self, image, key):
        image.panel, image.camera = self, key
        self.overlayChanged.connect(image.update)
        if not self._live:
            self._review_picture = image

    def camera_button(self, image):
        """Visibility follows the same rules as the overlay, including an empty selection."""
        camera = image.camera
        edit = btn("读数", lambda: self.choose(target=camera), "add", kind="flat")
        edit.setToolTip("单独调整此机位的画面读数")
        edit.setAccessibleName(f"{camera} 画面读数")
        edit.setStyleSheet("padding:2px 4px")
        edit.setFixedWidth(60)
        # Parent the button to the tile, not the panel. Qt drops the connection with the tile.
        image.edit_readouts = edit
        self.overlayChanged.connect(image.update_editor)
        return edit

    def overlay_keys(self, camera):
        return self.overrides.get(camera, self.keys)

    def customize(self, target, keys):
        if keys is None:
            self.overrides.pop(target, None)
        else:
            self.overrides[target] = list(keys)
        self._layout_signature = None
        self.remember()
        self.refresh()
        self.overlayChanged.emit()

    def remove_overlay(self, camera, key):
        self.customize(camera, [k for k in self.overlay_keys(camera) if k != key])

    def set_overlays(self, enabled, visible=None):
        visible = frozenset(visible) if visible is not None else None
        if self._active == enabled and self._visible == visible:
            return
        self._active = enabled
        self._visible = visible
        if not enabled:
            self.cancel_picker()
        self.refresh()
        self.overlayChanged.emit()

    @property
    def show_readouts(self):
        return self._active and self.overlay.isChecked()

    def reset_positions(self):
        self.positions.clear()
        self.sizes.clear()
        self.remember()
        self.overlayChanged.emit()

    def resize_readout(self, camera, key, scale):
        self.sizes[camera, key] = scale
        self.remember()
        self.overlayChanged.emit()

    def reset_one(self, camera, key):
        self.positions.pop((camera, key), None)
        self.remember()
        self.overlayChanged.emit()

    def remove_metric(self, key):
        if key in self.keys:
            self.keys.remove(key)
            self._reset_interval()
            if self.picker:
                self.picker.reject()
            self.changed()

    def clear(self):
        self.rows.clear()
        self._reset_interval()
        self.scope = None
        self.space, self.primary = "", {}
        self.quality = {}
        self.custom_window = None
        self._expired = False
        self.graph.marker_time = None
        self.source = ""
        self.refresh()
        self.overlayChanged.emit()

    def expire(self):
        """Blank current values while retaining the last visible history."""
        if self._expired:
            return
        self._expired = True
        self.primary = {}
        self.graph.marker_time = -math.inf
        self.refresh()
        self.overlayChanged.emit()

    def _numbers(self):
        for key, (_, value) in zip(self.keys, self.readings):
            text = _formatted(self.primary.get(key), self.definitions[key][1], 2)
            if value.text() != text:
                value.setText(text)

    def _reset_interval(self):
        self.measured.clear()
        self.measuring = False

    def measure_interval(self):
        """Manual ranges require no extra frame history, even for long captures."""
        if self.measuring:
            self.measuring = False
        elif self.measured:
            self._reset_interval()
        else:
            self.measured = {key: Interval() for key in self.keys if self.definitions[key][1] == "°"}
            self.measuring = bool(self.measured)
        self.refresh()

    def range_caption(self, key):
        stats = self.measured.get(key) or self.stats.get(key)
        if not stats or (self._expired and (self.measuring or not self.measured)):
            return "范围 —"
        return stats.caption()

    def add(self, t, result, ref, *, paint=True):
        if not result.get("primary_updated", True):
            return
        space = result["space"]
        changed_source = self.reference != ref or self.space != space
        self.reference, self.space = ref, space
        self.quality = result.get("quality") or {}
        self.primary = result.get("metrics", {})
        scope = (space, ref if space != "3d" else "", result.get("backend", ""))
        # Do not connect projection, monocular and triangulated measurements.
        gap = self._expired or bool(self.rows and t - self.rows[-1][0] > 0.25)
        if (
            scope != self.scope
            or (self.rows and t <= self.rows[-1][0])
            or (not gap and result.get("quality", {}).get("segment_changed"))
        ):
            self.rows.clear()
            self.custom_window = None
            if self.scope is not None:
                self._reset_interval()
        if self.rows and gap:
            self.rows.append((max(self.rows[-1][0], t - 1e-6), _GAP))
        if self.measuring:
            for key, stats in self.measured.items():
                if gap:
                    stats.append(key, t, None)
                stats.append(key, t, self.primary)
        self._expired = False
        self.graph.marker_time = None
        self.scope = scope
        self.rows.append((t, self.primary))
        self.source = source_text(result, ref)
        if changed_source:
            self.overlayChanged.emit()
        if paint:
            wait = 0.04 - (time.perf_counter() - self.last_plot)
            if not self._live or wait <= 0.0 or len(self.rows) == 1:
                self.refresh()
            else:
                self._numbers()
                if not self.pending_plot.isActive():
                    self.pending_plot.start(max(1, math.ceil(wait * 1000)))

    def promote(self, i):
        if 0 < i < len(self.keys):
            self.keys.insert(0, self.keys.pop(i))
            self.remember()
            self.refresh()
            self.overlayChanged.emit()

    def choose(self, key=None, *, target=None):
        # Reuse the same draft when returning from on-picture joint selection.
        if self.picker and not self.targeting and self.picker.target != target:
            self.picker.reject()
        if self.targeting:
            self._target(False)
        if self.picker is None:
            view = self._review_picture
            selected = self.chart_keys() if target == "chart" else self.overlay_keys(target)
            self.picker = MetricPicker(self, self.definitions, selected, live=self._live or view is not None,
                                       space=self.space or self.intended_space, quality=self.quality, target=target)
            if view is not None:
                enabled = view.isVisible() and bool(view.points)
                self.picker.pick_button.setEnabled(enabled)
                if not enabled:
                    self.picker.pick_button.setToolTip("显示有关键点的骨架画面后可点选关节")
            self.picker.pickJoint.connect(self._start_pick)
            self.picker.finished.connect(self._finish_pick)
        if key in self.definitions:
            self.picker.reset(*classify(key)[:2])
        present_inline(self.parentWidget() or self, self.picker, side_width=416)
        self.picker.search.setFocus()

    def _finish_pick(self, result):
        dialog, self.picker = self.picker, None
        if result and dialog.target:
            self.customize(dialog.target, None if dialog.follow else dialog.keys[:3])
        elif result and dialog.keys:
            if set(dialog.keys) != set(self.keys):
                self._reset_interval()
            self.keys = dialog.keys[:3]
            self.changed()
        dialog.deleteLater()
        self._target(False)

    def _target(self, active):
        self.targeting = active
        self.pick_hint.setVisible(active)
        self.legend.setVisible(not self.aside or active)
        self.select.setVisible(not self.aside or active)
        self.select.setText("返回选择" if active else "选择指标")
        self._layout_readings()
        self.overlayChanged.emit()

    def _start_pick(self):
        self.picker._inline_surface.hide()
        self.picker.hide()
        self._target(True)

    def pick_joint(self, point, camera):
        if self.targeting and joint_filter(point):
            self.picker.filter_joint(point)
            self.choose()

    def cancel_picker(self):
        if self.picker:
            self.picker.reject()

    def hideEvent(self, event):
        self.cancel_picker()
        super().hideEvent(event)

    def _layout_readings(self):
        # When the reference picture is hidden the toolbar is the only place
        # to read the primary value (also true for saved-data playback).
        numbers = not (self.show_readouts and (self._visible is None or self.reference in self._visible)
                       and set(self.keys).issubset(self.overlay_keys(self.reference)))
        signature = (
            self.width(),
            self.targeting,
            numbers,
            self._live,
            tuple(self.keys),
            self.plot.isChecked(),
        )
        if signature == self._layout_signature:
            return
        self._layout_signature = signature
        for i, (_, value) in enumerate(self.readings):
            self.cells[i].setVisible(not self.targeting and i < len(self.keys))
            value.setVisible(numbers)
            self.cells[i].layout().activate()

        width = self.width()
        fields = [cell for cell in self.cells if not cell.isHidden()]
        needed = sum(c.sizeHint().width() for c in fields) + len(fields) * 8
        if self.targeting:
            needed = self.pick_hint.sizeHint().width()
        wrap = not self.aside and needed + self.controls.sizeHint().width() + 4 > width
        self.legend.layout().invalidate()
        self.legend.layout().setDirection(
            QBoxLayout.TopToBottom if needed > width else QBoxLayout.LeftToRight
        )
        self.bar.layout().setDirection(QBoxLayout.TopToBottom if wrap else QBoxLayout.LeftToRight)
        self.legend.layout().activate()
        self.bar.layout().activate()
        self.setMaximumHeight(16777215 if self.plot.isChecked() else self.bar.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_readings()

    def _inspect(self, index):
        if index >= len(self.keys):
            return
        if index and "chart" not in self.overrides:
            self.promote(index)
            index = 0
        field = self.numbers.fields[index][0] if self.aside else self.readings[index][0]
        QToolTip.showText(field.mapToGlobal(field.rect().bottomLeft()), self.details(self.keys[index]), field)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.ToolTip, QEvent.FocusIn):
            for key, pair in zip(self.keys, self.readings):
                if watched in pair:
                    text = self.details(key)
                    if key != self.keys[0] and "chart" not in self.overrides:
                        text += "\n点按名称设为主曲线"
                    if event.type() == QEvent.FocusIn:
                        watched.setAccessibleDescription(text)
                        break
                    QToolTip.showText(event.globalPos(), text, watched)
                    return True
        return super().eventFilter(watched, event)

    def details(self, key):
        """Use the same observation run as the visible range, including a stopped measurement."""
        name, unit = self.definitions[key]
        current = _formatted(self.primary.get(key), unit, 2)
        lines = [f"{name}    当前 {current}"]
        if self.source:
            lines.append(f"当前来源    {self.source}")
        stats = self.measured.get(key)
        if stats is not None:
            lines.append("测量中" if self.measuring else "已停止测量")
        else:
            stats = Interval()
            start, end = self.graph.window
            for t, vals in self.rows:
                if start <= t <= end:
                    stats.append(key, t, None if vals is _GAP else vals)
        if stats.count:
            lines.extend(
                [
                    f"连续时段    {stats.start:.3f} – {stats.end:.3f} 秒",
                    f"最大值    {_formatted(stats.highest, unit, 2)}    {stats.at_high:.3f} 秒",
                    f"最小值    {_formatted(stats.lowest, unit, 2)}    {stats.at_low:.3f} 秒",
                    f"平均值    {_formatted(stats.mean, unit, 2)}",
                ]
            )
            if stats.amplitude is not None:
                name = "时段角度变化范围" if unit == "°" else "最大值与最小值之差"
                lines.append(f"{name}    {_formatted(stats.amplitude, unit, 2)}")
            if key.endswith("_yaw_deg"):
                lines.append("水平朝向按连续角度统计")
        else:
            lines.extend(["当前没有连续有效读数", f"适用条件    {availability(key, unit)}"])
        if stats.observations:
            lines.append(f"有效采样    {stats.valid} / {stats.observations}（{stats.valid / stats.observations:.0%}）")
        return "\n".join(lines)

    def chart_keys(self):
        if "chart" in self.overrides:
            return self.overrides["chart"]
        if not self.keys:
            return []
        unit = self.definitions[self.keys[0]][1]
        return [key for key in self.keys if self.definitions[key][1] == unit]

    def _ranges(self, rows, chart):
        """Compute all displayed curves and card ranges from the same filtered rows."""
        self.stats = {}
        curves = {}
        for key in dict.fromkeys([*chart, *self.keys]):
            if self.definitions[key][1] == "°":
                stats = self.stats[key] = Interval()
                if key in chart:
                    curves[key] = [(t, stats.append(key, t, vals)) for t, vals in rows]
                else:
                    for t, vals in rows:
                        stats.append(key, t, vals)
            elif key in chart:
                curves[key] = [(t, vals.get(key) if vals is not None else None) for t, vals in rows]
        self.measure.setVisible(self._live and any(key in self.stats for key in self.keys))
        title, tip = ("结束测量", "停止更新测量范围") if self.measuring else (
            ("重置范围", "返回当前曲线时段") if self.measured else ("测量范围", "从下一帧开始统计角度范围"))
        if title != self.measure.text() or not self.measure.toolTip():
            self.measure.setText(title)
            self.measure.setToolTip(tip)
            self.measure.setAccessibleName(tip)
        return [curves[key] for key in chart]

    def refresh(self, *_):
        self.pending_plot.stop()
        self.last_plot = time.perf_counter()
        self._numbers()
        end = self.rows[-1][0] if self.rows else 0.0
        span = self.window.currentData()
        start = max(0.0, end - span)
        window = (start, max(end, start + 0.1))
        if self.custom_window and self.rows and self.custom_window[0] >= self.rows[0][0]:
            window = self.custom_window
        else:
            self.custom_window = None
        rows = [(t, None if vals is _GAP else vals) for t, vals in self.rows if window[0] <= t <= window[1]]
        chart = self.chart_keys()
        curves = self._ranges(rows, chart)
        if self.aside:
            self.numbers.refresh()
        for key, (field, value), extent in zip(self.keys, self.readings, self.extents):
            name, u = self.definitions[key]
            style = metric_style(key)
            if field.property("metric") != key:
                field.setProperty("metric", key)
                field.setText(name)
                field.setAccessibleDescription(f"{name}（{u}），点按查看详情")
                field.setStyleSheet(f"color:{style.color};padding:3px 4px;font-weight:600")
                reserve = "180.00°" if u == "°" else f"−0000.00 {u}"
                value.setMinimumWidth(value.fontMetrics().horizontalAdvance(reserve))
                extent.setVisible(u == "°")
                extent.setMinimumWidth(extent.fontMetrics().horizontalAdvance("−180.0° 至 180.0°   变化 360.0°"))
            if u == "°" and not self.aside:
                text = self.range_caption(key)
                if extent.text() != text:
                    extent.setText(text)
        styles = [metric_style(k) for k in chart]
        legends = [self.definitions[k] for k in chart]
        independent = "chart" in self.overrides and self.plot.isChecked()
        self.chart_legend.setVisible(independent)
        if independent:
            self.chart_legend.set_entries(legends, styles)
        self.graph.samples = curves[0] if curves else []
        self.graph.overlays, self.graph.styles = curves[1:], styles
        self.graph.labels = legends
        self.graph.window = window
        self.graph.domain = (self.rows[0][0], end) if self.rows else None
        self._layout_readings()
        self.graph.update()

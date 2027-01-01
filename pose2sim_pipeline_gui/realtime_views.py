"""MotionLab live views. An overlay always belongs to its own observation."""

from __future__ import annotations

from collections import deque, namedtuple
import math
import time

from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy, QMenu

from .lab_canvas import LINKS, StickView, Trace, curve_style, pen
from .lab_ui import box, col, label, btn, combo, note, check, prompt

_Field = namedtuple("_Field", "joint coordinate field")
_SPACE = {"2d": "二维投影", "3d": "多目三维", "mono": "单目估计"}


def source_text(result, ref):
    space = result.get("space", "")
    return _SPACE.get(space, space) + (f" · {ref}" if space != "3d" else "")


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
        self.layers = dict(
            image=True, bones=True, dots=True, names=False, scores=False, trails=False, angles=False
        )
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
        self.click = QTimer(self)
        self.click.setSingleShot(True)
        self.click.timeout.connect(self._focus)

    def show_frame(self, frame, points=None, scores=None, angles=None):
        if frame is None:
            self.frame = None
            self.image = QImage()
            self.points = {}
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

    def mouseDoubleClickEvent(self, event):
        self.click.stop()
        self.pending = None
        self.enlarged.emit()

    def mousePressEvent(self, event):
        self.pending = None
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

    def mouseReleaseEvent(self, event):
        if getattr(self, "pending", None):
            from PySide6.QtWidgets import QApplication

            self.lock = time.monotonic() - self.pending[2] >= 0.5
            self.click.start(0 if self.lock else QApplication.doubleClickInterval())

    def _focus(self):
        if self.pending and self.frame and self.frame.segment == self.pending[3] and self.layers["image"]:
            self.focusAt.emit(*self.pending[:2], self.lock)
            self.pending = None

    def paintEvent(self, event):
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
            if self._painted != self.frame.key:
                self._painted = self.frame.key
                self.displayed.append(time.perf_counter())
                self.receipt_ms.append((self.displayed[-1] - self.frame.received) * 1000)
                self.paints += 1

            def point(xy):
                return QPointF(x + k * xy[0], y + k * xy[1])

            pts = {key: point(v) for key, v in self.points.items()}
            if self.layers["trails"]:
                p.setPen(pen("#d29942", 2))
                for a, b in zip(self.trail, list(self.trail)[1:]):
                    for key in ("LWrist", "RWrist", "LAnkle", "RAnkle", "Hip"):
                        if key in a and key in b:
                            p.drawLine(point(a[key]), point(b[key]))
            if self.layers["bones"]:
                for color, width in (("#aa151716", 4.6), ("#fafaf5", 2.1)):
                    p.setPen(pen(color, width))
                    for a, b in LINKS:
                        if a in pts and b in pts:
                            p.drawLine(pts[a], pts[b])
            for key, pt in pts.items():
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


class Skeleton(StickView):
    def __init__(self):
        super().__init__()
        self.pan = QPointF()
        self.origin = None
        self.show_ground = False
        self.axes = True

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
        self.hint = label("三维骨架", "heading")
        return col(box(self.hint, None, button), (self, 1))


class MetricPanel(QWidget):
    def __init__(self):
        super().__init__()
        from .realtime_vision import METRICS

        self.definitions = METRICS
        self.keys = ["left_knee_deg", "right_knee_deg"]
        self.rows = deque(maxlen=5400)
        self.scope = None
        self.graph = Trace()
        self.graph.include_zero = False
        self.graph.setMaximumHeight(210)
        self.graph.setMinimumHeight(80)
        self.window = combo([("最近 3 秒", 3), ("最近 10 秒", 10), ("最近 30 秒", 30), ("最近 60 秒", 60)])
        self.window.setCurrentIndex(1)
        self.window.setFixedWidth(124)
        self.readings = []
        cells = []
        for i in range(3):
            field = btn("", lambda n=i: self.promote(n), kind="flat")
            value = label("—", "number")
            stats = label("", "muted")
            stats.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.readings.append((field, value, stats))
            cells.append(col(box(field, value, None, gap=2), stats, gap=0))
        self.cells = cells
        self.title = label("观察指标", "heading")
        self.source = label("", "muted")
        self.large = check("大字")
        self.large.toggled.connect(self.refresh)
        self.window.currentIndexChanged.connect(self.refresh)
        self.plot = check("曲线", True)
        self.plot.toggled.connect(self.graph.setVisible)
        self.plot.toggled.connect(self.refresh)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(
            box(
                self.title,
                self.source,
                None,
                self.large,
                self.plot,
                self.window,
                btn("选择指标", self.choose, "tune"),
            )
        )
        layout.addWidget(box(*[(w, 1) for w in cells]))
        layout.addWidget(self.graph, 1)
        self.refresh()

    def clear(self):
        self.rows.clear()
        self.scope = None
        self.source.clear()
        self.refresh()

    def add(self, t, result, ref, *, paint=True):
        space = result["space"]
        scope = (space, ref if space != "3d" else "", result.get("backend", ""))
        # Do not connect projection, monocular and triangulated measurements.
        if (
            scope != self.scope
            or result.get("quality", {}).get("segment_changed")
            or (self.rows and t <= self.rows[-1][0])
        ):
            self.rows.clear()
        if self.rows and t - self.rows[-1][0] > 0.25:
            self.rows.append((t - 1e-6, {}))
        self.scope = scope
        self.rows.append((t, result.get("metrics", {})))
        self.source.setText(source_text(result, ref))
        if paint:
            self.refresh()

    def promote(self, i):
        if i < len(self.keys):
            self.keys.insert(0, self.keys.pop(i))
            self.refresh()

    def choose(self):
        dialog, layout = prompt(self, "观察指标", 494)
        options = []
        for i in range(3):
            control = combo(
                [("不显示", "")] + [(f"{name}  ·  {unit}", key) for key, (name, unit) in self.definitions.items()]
            )
            control.setCurrentIndex(max(0, control.findData(self.keys[i] if i < len(self.keys) else "")))
            control.setMaxVisibleItems(15)
            options.append(control)
            layout.addWidget(control)
        layout.addWidget(note("曲线比较与第一项单位相同的读数。点指标名称切换主曲线。"))
        layout.addWidget(box(None, btn("取消", dialog.reject), btn("应用", dialog.accept, primary=True)))
        if dialog.exec():
            self.keys = list(dict.fromkeys(c.currentData() for c in options if c.currentData())) or self.keys
            self.refresh()
        dialog.deleteLater()

    def refresh(self, *_):
        end = self.rows[-1][0] if self.rows else 0.0
        span = self.window.currentData()
        start = max(0.0, end - span)
        rows = [(t, vals) for t, vals in self.rows if t >= start]
        curves, styles = [], []
        unit = self.definitions.get(self.keys[0], ("", ""))[1]
        for i, (field, value, stats) in enumerate(self.readings):
            visible = i < len(self.keys) and (not self.large.isChecked() or not i)
            self.cells[i].setVisible(visible)
            if i >= len(self.keys):
                continue
            key = self.keys[i]
            name, u = self.definitions.get(key, (key, ""))
            style = metric_style(key)
            if field.text() != name:
                field.setText(name)
                field.setStyleSheet(f"color:{style.color};padding:3px 4px;font-weight:600")
            text = rows[-1][1].get(key) if rows else None
            value.setText("—" if text is None else f"{text:.2f} {u}")
            size = 54 if self.large.isChecked() else 20
            if value.property("valueSize") != size:
                value.setProperty("valueSize", size)
                value.setStyleSheet(f"font-size:{size}px;color:{style.color};font-weight:600")
            series = [(t, vals.get(key)) for t, vals in rows]
            valid = [(v, t) for t, v in series if v is not None and math.isfinite(v)]
            if valid:
                peak, at = max(valid)
                low = min(valid)[0]
                avg = sum(v for v, _ in valid) / len(valid)
                summary = f"范围 {low:.1f}–{peak:.1f}  ·  均值 {avg:.1f}  ·  有效 {len(valid) / len(rows):.0%}"
                stats.setText(stats.fontMetrics().elidedText(summary, Qt.ElideRight, max(10, stats.width())))
                stats.setToolTip(f"{summary}\n最大值出现于 {at:.3f} 秒，变化范围 {peak - low:.2f} {u}")
            else:
                stats.setText("暂无有效观测")
                stats.setToolTip("")
            if u == unit:
                curves.append(series)
                styles.append(style)
        self.graph.samples = curves[0] if curves else []
        self.graph.overlays, self.graph.styles = curves[1:], styles
        self.graph.window = (start, max(end, start + 0.1))
        self.graph.update()

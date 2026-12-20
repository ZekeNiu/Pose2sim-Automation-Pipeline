"""Interactive projections, VTP mesh view, preview thumbnails and time-domain plots."""

from __future__ import annotations

import ctypes as ct
import math
import numpy as np

from PySide6.QtCore import QPointF, Qt, QRectF, Signal
from PySide6.QtGui import QPainter, QPen, QColor, QImage, QPainterPath, QFont, QSurfaceFormat, QPolygonF
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget, QSizePolicy
from .lab_osim import world_vertices

LINKS = [("Head", "Neck"), ("Neck", "Hip"), ("RShoulder", "LShoulder"), ("LHip", "RHip")]
for side in "RL":
    for chain in [
        ("Neck", "Shoulder", "Elbow", "Wrist"),
        ("Hip", "Knee", "Ankle", "Heel", "BigToe", "SmallToe", "Ankle"),
        ("Shoulder", "Hip"),
    ]:
        pts = [side + k if k != "Neck" else k for k in chain]
        LINKS += list(zip(pts, pts[1:]))
SELECTABLE = {
    side + key: prefix + "_" + key.lower()
    for side, prefix in (("R", "right"), ("L", "left"))
    for key in ("Shoulder", "Hip", "Knee", "Elbow", "Wrist", "Ankle", "BigToe", "Heel", "Forearm")
}
SELECTABLE.update(Hip="pelvis", Neck="neck", Lumbar="lumbar", Head="head")


def pen(color, width):
    return QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


class CameraView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(100, 80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QImage()
        self.name = ""
        self.points = {}

    def show_frame(self, name, bgr, points=None):
        self.name = name
        self.points = points or {}
        if bgr is not None:
            bgr = np.ascontiguousarray(bgr)
            self.image = QImage(
                bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888
            ).copy()
        else:
            self.image = QImage()
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), 9, 9)
            p.fillPath(path, QColor("#f1f1ee"))
            p.setClipPath(path)
            if self.image.isNull():
                p.setPen(QColor("#787870"))
                p.drawText(self.rect(), Qt.AlignCenter, self.name or "等待画面")
                return
            w, h = self.image.width(), self.image.height()
            k = min(self.width() / w, self.height() / h)
            x, y = (self.width() - w * k) / 2, (self.height() - h * k) / 2
            p.drawImage(QRectF(x, y, w * k, h * k), self.image)
            pts = {n: QPointF(x + k * v[0], y + k * v[1]) for n, v in self.points.items()}
            for color, size in (("#99000000", 3.4), ("#ffffec", 1.5)):
                p.setPen(pen(color, size))
                for a, b in LINKS:
                    if a in pts and b in pts:
                        p.drawLine(pts[a], pts[b])
            p.setBrush(QColor("#fff"))
            p.setPen(pen("#332d24", 1))
            for pt in pts.values():
                p.drawEllipse(pt, 2.5, 2.5)
            if self.name:
                rect = QRectF(9, 9, p.fontMetrics().horizontalAdvance(self.name) + 20, 25)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#bc20201d"))
                p.drawRoundedRect(rect, 6, 6)
                p.setPen(Qt.white)
                p.drawText(rect, Qt.AlignCenter, self.name)


class Orbit:
    def start_view(self):
        self.setMinimumSize(180, 180)
        self.press = None
        self.setCursor(Qt.OpenHandCursor)
        self.reset_view()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = 0.75, -0.13, 1.0
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.press = event.position()
        self.setCursor(Qt.ClosedHandCursor)
        self.last = self.press

    def mouseMoveEvent(self, event):
        if self.press is not None:
            dx = event.position() - self.last
            self.last = event.position()
            self.yaw += dx.x() * 0.012
            self.pitch = max(-1.4, min(1.4, self.pitch - dx.y() * 0.009))
            self.update()

    def mouseReleaseEvent(self, event):
        if self.press is not None and (self.press - event.position()).manhattanLength() < 5:
            hits = getattr(self, "hits", {})
            if hits:
                nearest = min(hits, key=lambda name: (hits[name] - event.position()).manhattanLength())
                if (hits[nearest] - event.position()).manhattanLength() < 20:
                    self.picked.emit(SELECTABLE[nearest])
        self.press = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def wheelEvent(self, event):
        self.zoom = max(0.4, min(4, self.zoom * math.exp(event.angleDelta().y() / 1200)))
        self.update()

    def rotation(self):
        a, b, c, d = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        return np.array([[a, 0, b], [-b * d, c, a * d], [-b * c, -d, a * c]], np.float32)


class StickView(Orbit, QWidget):
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.start_view()
        self.points, self.hits = {}, {}
        self.joints = {"right_knee"}
        self.message = "开始预览后显示三维骨架"
        self.center = None

    def paintEvent(self, event):
        self.hits = {}
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()
            if not self.points:
                p.setPen(QColor("#82827c"))
                p.drawText(
                    self.rect().adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap, self.message
                )
                return
            data = {k: np.array(v, dtype=float) for k, v in self.points.items() if np.isfinite(v).all()}
            for key, a, b in (("Hip", "LHip", "RHip"), ("Neck", "LShoulder", "RShoulder")):
                if key not in data and a in data and b in data:
                    data[key] = (data[a] + data[b]) / 2
            if "Head" not in data and "Nose" in data:
                data["Head"] = data["Nose"]
            if not data:
                return
            if self.center is None:
                arr = np.array(list(data.values()))
                self.center = (arr.min(0) + arr.max(0)) / 2
                self.height_m = max(1.65, np.ptp(arr[:, 1]) * 1.1)
            center = self.center.copy()
            if "Hip" in data:
                center[[0, 2]] = data["Hip"][[0, 2]]
            rot = self.rotation()
            scale = min(h / self.height_m, w / 1.65) * 0.88 * self.zoom

            def project(v):
                a, b, _ = rot @ (v - center)
                return QPointF(w / 2 + a * scale, h / 2 - b * scale)

            p.setPen(pen("#e7e7e1", 1))
            for i in np.arange(-1, 1.01, 0.25):
                for a, b in (([i, 0, -1], [i, 0, 1]), ([-1, 0, i], [1, 0, i])):
                    p.drawLine(
                        project(center * np.array([1, 0, 1]) + a), project(center * np.array([1, 0, 1]) + b)
                    )
            pts = {k: project(v) for k, v in data.items()}
            for a, b in LINKS:
                if a not in pts or b not in pts:
                    continue
                p.setPen(pen("#9b9c94" if b.startswith("L") else "#32332f", max(2.0, scale * 0.022)))
                p.drawLine(pts[a], pts[b])
            for k, pt in pts.items():
                if k not in {x for e in LINKS for x in e}:
                    continue
                active = SELECTABLE.get(k) in self.joints
                if k in SELECTABLE:
                    self.hits[k] = pt
                if active:
                    p.setBrush(QColor("#efe6d2"))
                    p.setPen(pen("#ae8c53", 1.2))
                    p.drawEllipse(pt, 13, 13)
                p.setPen(pen("#22231f", 1.7))
                p.setBrush(QColor("#242421" if active else "white"))
                r = 5.3 if k in SELECTABLE else 3.4
                p.drawEllipse(pt, r, r)


class ModelView(Orbit, QOpenGLWidget):
    """Use the Windows OpenGL 1.1 compatibility API with a real depth buffer."""

    picked = Signal(str)

    def __init__(self):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.start_view()
        self.model = None
        self.joints = {"right_knee"}
        self.hits = {}
        self.index = 0

    def load(self, data):
        self.model, self.index = data, 0
        self._cached_index = 0
        self._vertices = verts = world_vertices(data, 0)
        self.center = (verts.min((0, 1)) + verts.max((0, 1))) * 0.5
        self.span = max(1.45, float(np.ptp(verts[:, :, 1])) * 1.16)
        self.reset_view()

    def initializeGL(self):
        self.gl = ct.WinDLL("opengl32.dll")
        self.gl.glEnable(0x0B71)  # depth test

    def paintGL(self):
        gl = self.gl
        gl.glClearColor(*[ct.c_float(1) for _ in range(4)])
        gl.glEnable(0x0B71)
        gl.glDepthMask(1)
        gl.glDisable(0x0C11)
        gl.glClear(0x4100)
        if self.model is None:
            return
        # Rotate every triangle and overlay from one immutable frame. Never
        # accumulate vertex transforms across drag events.
        if self._cached_index != self.index:
            self._vertices = world_vertices(self.model, self.index)
            self._cached_index = self.index
        verts = self._vertices
        rotation = self.rotation()
        root = self.model["poses"][:, 0, :, 3]
        center = self.center + (root[self.index] - root[0]) * [1, 0, 1]
        v = (verts - center.astype(np.float32)) @ rotation.T
        normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1.0e-10)
        light = np.abs(normals @ np.array([-0.34, 0.64, 0.69], np.float32))
        shade = 0.22 + 0.68 * light + 0.07 * np.abs(normals[:, 2])
        color = np.repeat(shade[:, None] * np.array([[0.99, 0.96, 0.89]], np.float32), 3, axis=0)
        height = max(1, self.height())
        scale = 2 * self.zoom / self.span * min(1, self.width() / height * 1.34)
        aspect = height / max(1, self.width())
        factor = np.array([scale * aspect, scale, -0.14])
        v = v * factor.astype(np.float32)
        gl.glColor3f(*map(ct.c_float, (0.90, 0.90, 0.88)))
        gl.glBegin(1)
        for i in np.arange(-1, 1.01, 0.25):
            for point in ((i, 0, -1), (i, 0, 1), (-1, 0, i), (1, 0, i)):
                coord = (rotation @ (np.asarray(point) - [0, center[1], 0])) * factor
                gl.glVertex3f(*map(ct.c_float, coord))
        gl.glEnd()
        v = np.ascontiguousarray(v, dtype=np.float32)
        color = np.ascontiguousarray(color, dtype=np.float32)
        gl.glEnableClientState(0x8074)
        gl.glEnableClientState(0x8076)
        gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(v.ctypes.data))
        gl.glColorPointer(3, 0x1406, 0, ct.c_void_p(color.ctypes.data))
        gl.glDrawArrays(4, 0, v.size // 3)
        gl.glDisableClientState(0x8076)
        gl.glDisableClientState(0x8074)
        self.hits = {}
        gl.glDisable(0x0B71)
        for name, joint in SELECTABLE.items():
            if name not in self.model:
                continue
            x, y, _ = (rotation @ (self.model[name][self.index] - center)) * factor
            self.hits[name] = QPointF((1 + x) * self.width() / 2, (1 - y) * height / 2)
            if joint not in self.joints:
                continue
            for radius, mode, rgb in (
                (12, 2, (0.62, 0.46, 0.21)),
                (5, 9, (1, 1, 1)),
                (3, 9, (0.14, 0.14, 0.12)),
            ):
                gl.glColor3f(*map(ct.c_float, rgb))
                gl.glBegin(mode)
                for angle in np.linspace(0, math.tau, 40, endpoint=False):
                    gl.glVertex2f(
                        ct.c_float(x + 2 * radius * math.cos(angle) / self.width()),
                        ct.c_float(y + 2 * radius * math.sin(angle) / height),
                    )
                gl.glEnd()
        gl.glEnable(0x0B71)


def scale_ticks(lo, hi, height):
    """Keep the zero line without crowding nearby labels on an asymmetric trace."""
    zero_inside = lo < 0 < hi
    middle = 0.0 if zero_inside and min(-lo, hi) * height / (hi - lo) >= 20 else (lo + hi) * 0.5
    return lo, middle, hi


CURVE_COLORS = ("#14766a", "#bc4921", "#845692", "#947011")


def _symbol(painter, index, x, y, size):
    """Shapes distinguish the series even when the user cannot separate their colours."""
    if index == 1:
        painter.drawRoundedRect(QRectF(x - size, y - size, 2 * size, 2 * size), 1, 1)
    elif index == 2:
        r = size * 1.3
        painter.drawPolygon(
            QPolygonF([QPointF(x - r, y), QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r)])
        )
    elif index == 3:
        r = size * 1.2
        painter.drawPolygon(QPolygonF([QPointF(x - r, y + size), QPointF(x, y - r), QPointF(x + r, y + size)]))
    else:
        painter.drawEllipse(QPointF(x, y), size, size)


class CurveLegend(QWidget):
    """One stable row. Long labels elide before the current reading does."""

    def __init__(self):
        super().__init__()
        self.entries = []
        self.setFixedHeight(27)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def set_entries(self, entries):
        if self.entries == entries:
            return
        self.entries = entries
        text = "\n".join(f"{title}   {reading}" for title, reading in entries)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.update()

    def paintEvent(self, event):
        if not self.entries:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            font = p.font()
            font.setPixelSize(13)
            p.setFont(font)
            fm = p.fontMetrics()
            # A nominal value width keeps labels still during playback.
            width = min(
                self.width() / len(self.entries),
                max(fm.horizontalAdvance(title) for title, _ in self.entries) + 91,
            )
            for index, (title, reading) in enumerate(self.entries):
                left = index * width
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(CURVE_COLORS[index]))
                _symbol(p, index, left + 6, self.height() / 2, 4)
                value_width = max(fm.horizontalAdvance(reading), fm.horizontalAdvance("−99.9"))
                space = width - 26
                show_reading = space > value_width + 55
                max_label = space - value_width - 7 if show_reading else space
                title = fm.elidedText(title, Qt.ElideMiddle, int(max_label))
                p.setPen(QColor("#353531"))
                p.drawText(
                    QRectF(left + 17, 0, max_label, self.height()), Qt.AlignLeft | Qt.AlignVCenter, title
                )
                if show_reading:
                    p.setPen(QColor(CURVE_COLORS[index]))
                    p.drawText(
                        QRectF(left + 24 + fm.horizontalAdvance(title), 0, value_width + 3, self.height()),
                        Qt.AlignLeft | Qt.AlignVCenter,
                        reading,
                    )


def trace_path(samples, x, y):
    path = QPainterPath()
    gap = True
    for t, v in samples:
        if v is None or not math.isfinite(v):
            gap = True
            continue
        (path.moveTo if gap else path.lineTo)(x(t), y(v))
        gap = False
    return path


class Trace(QWidget):
    def __init__(self):
        super().__init__()
        self.samples = []
        self.overlays = []
        self.cursor = None
        self.setMinimumHeight(86)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setFont(QFont("Segoe UI", 9))
            pts = self.samples
            series = [pts, *self.overlays]
            values = [v for line in series for _, v in line if v is not None and math.isfinite(v)] or [0.0]
            lo, hi = min(0.0, min(values)), max(0.0, max(values))
            if hi - lo < 0.01:
                hi = lo + 1
            left, right = (pts[0][0], pts[-1][0]) if pts else (0, 10)
            x = lambda t: 56 + (self.width() - 80) * (t - left) / max(1.0e-6, right - left)
            y = lambda v: 10 + (self.height() - 38) * (hi - v) / (hi - lo)
            ticks = scale_ticks(lo, hi, self.height() - 38)
            if lo < 0 < hi and 0.0 not in ticks:
                p.setPen(pen("#deded8", 1))
                p.drawLine(QPointF(x(left), y(0)), QPointF(x(right), y(0)))
            for v in ticks:
                p.setPen(pen("#deded8" if v == 0 else "#edede8", 1))
                p.drawLine(QPointF(x(left), y(v)), QPointF(x(right), y(v)))
                p.setPen(QColor("#787870"))
                places = 1 if hi - lo >= 0.2 else 2 if hi - lo >= 0.02 else 3
                p.drawText(QRectF(0, y(v) - 10, 51, 20), Qt.AlignRight | Qt.AlignVCenter, f"{v:.{places}f}")
            precision = 1 if right - left >= 0.5 else 2 if right - left >= 0.05 else 3
            for t in np.linspace(left, right, 6 if right > left else 1):
                p.setPen(pen("#f1f1ee", 1))
                p.drawLine(QPointF(x(t), 10), QPointF(x(t), self.height() - 28))
                p.setPen(QColor("#787870"))
                p.drawText(
                    QRectF(min(self.width() - 68, x(t) - 34), self.height() - 22, 68, 20),
                    Qt.AlignCenter,
                    f"{t:.{precision}f} s",
                )
            colors = CURVE_COLORS if self.overlays else ("#2d302b",)
            for samples, color in zip(series, colors):
                p.setPen(pen(color, 1.9 if self.overlays else 2.15))
                p.drawPath(trace_path(samples, x, y))
            if self.cursor is not None:
                p.setPen(pen("#b19564", 1))
                p.drawLine(QPointF(x(self.cursor), 8), QPointF(x(self.cursor), self.height() - 22))
            for i, samples in enumerate(series):
                if not samples:
                    continue
                t = self.cursor if self.cursor is not None else samples[-1][0]
                v = next((v for time, v in reversed(samples) if time == t), None)
                if v is None or not math.isfinite(v):
                    continue
                p.setBrush(QColor(colors[i]))
                p.setPen(pen("#fff", 2))
                _symbol(p, i, x(t), y(v), 4.8)

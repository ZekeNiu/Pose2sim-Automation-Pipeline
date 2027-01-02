"""Select the same action, person and visible joints in each working video."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QDialog, QListWidget, QListWidgetItem, QSlider, QVBoxLayout, QWidget

from .analysis_options import POINT_NAMES
from .lab_ui import box, btn, col, combo, edit, label, line, note
from .sync_selection import inputs, people_at, validate_response


class SyncImage(QWidget):
    picked = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 160)
        self.image = QImage()
        self.people = {}
        self.person = None
        self.selected = set()
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("点击人物框选择人物，点击其关节更改同步点")

    def transform(self):
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), scale

    def overlays(self):
        rect, scale = self.transform()
        for person, visible in self.people.items():
            points = {k: rect.topLeft() + QPointF(x * scale, y * scale) for k, (x, y) in visible.items()}
            xs, ys = [p.x() for p in points.values()], [p.y() for p in points.values()]
            bounds = QRectF(min(xs) - 12, min(ys) - 12, max(xs) - min(xs) + 24, max(ys) - min(ys) + 24)
            yield person, bounds, points

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#eeeee9"))
            if self.image.isNull():
                return
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setRenderHint(QPainter.Antialiasing)
            p.drawImage(self.transform()[0], self.image)
            for person, bounds, points in self.overlays():
                active = person == self.person
                color = QColor("#ffcf58" if active else "#ffffff")
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(color, 2))
                p.drawRect(bounds)
                tag = QRectF(bounds.left(), max(0, bounds.top() - 24), 40, 24)
                p.fillRect(tag, color)
                p.setPen(QColor("#20201f"))
                p.drawText(tag, Qt.AlignCenter, str(person + 1))
                if active:
                    for name, pt in points.items():
                        p.setBrush(color if name in self.selected else QColor("#ffffff"))
                        p.drawEllipse(pt, 4, 4)

    def mousePressEvent(self, event):
        if self.image.isNull() or event.button() != Qt.LeftButton:
            return
        pos = event.position()
        hits = []
        for person, bounds, points in self.overlays():
            if bounds.contains(pos):
                distance, key = min(
                    (math.hypot(pt.x() - pos.x(), pt.y() - pos.y()), k) for k, pt in points.items()
                )
                hits.append((distance, person, key))
        if hits:
            distance, person, key = min(hits)
            self.picked.emit(person, key if person == self.person and distance <= 11 else "")


def _name(name, index):
    if name in POINT_NAMES:
        return POINT_NAMES[name]
    if 23 <= index < 91:
        return f"面部点 {index - 22}"
    if 91 <= index < 133:
        return ("左手点 " if index < 112 else "右手点 ") + str((index - 91) % 21 + 1)
    return f"关节点 {index + 1}"


class SyncPanel(QDialog):
    """One response per staged trial. No edits to videos or pose JSONs."""

    def __init__(self, anchor, request):
        super().__init__(anchor)
        self.setWindowTitle("选择同步动作")
        self.request = request
        self.result_data = None
        self.records = [None] * len(request["cameras"])
        self.cam = None
        self.cap = None
        self.decoded = None
        self.files = {}
        self.image = SyncImage()
        self.camera = combo(
            [
                (f"机位 {i + 1}" if c.lower() == f"cam{i + 1:02d}" else f"机位 {i + 1}　{c}", i)
                for i, c in enumerate(request["cameras"])
            ]
        )
        self.person = combo([])
        self.time = edit()
        self.radius = edit()
        self.time.setFixedWidth(86)
        self.radius.setFixedWidth(70)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("定位同步动作")
        self.next = btn("下一机位", self.advance, primary=True)
        self.cancel = btn("取消分析", self.reject)
        self.status = note("")
        self.frame = label("")
        self.points = QListWidget()
        self.points.setStyleSheet("QListWidget::item {padding: 4px 1px}")
        self.points.setAccessibleName("各机位共用的同步关节")
        self.points.setMinimumWidth(140)
        self.items = {}
        for key, idx in request["points"].items():
            item = QListWidgetItem(_name(key, idx), self.points)
            item.setCheckState(Qt.Checked if key in request["selected"] else Qt.Unchecked)
            self.items[key] = item
        self.points.itemChanged.connect(self._points_changed)
        self.image.picked.connect(self._pick)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.setInterval(65)
        self.delay.timeout.connect(self._decode)
        self.timeline.valueChanged.connect(self._seek)
        self.time.editingFinished.connect(self._jump)
        self.person.currentIndexChanged.connect(self._person_changed)
        self.camera.currentIndexChanged.connect(self._change_camera)
        self.finished.connect(self._release)
        self.keys_summary = label("同步关节", "heading")
        side = col(
            self.keys_summary,
            box(btn("全选", lambda: self._all(True)), btn("清空", lambda: self._all(False))),
            (self.points, 1),
        )
        side.setFixedWidth(178)
        view = col(
            (self.image, 1),
            self.timeline,
            box(
                btn("上一帧", lambda: self._step(-1)),
                btn("下一帧", lambda: self._step(1)),
                self.frame,
                None,
                self.time,
                label("秒"),
                label("±"),
                self.radius,
                label("秒"),
            ),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        layout.addWidget(box(label("选择同步动作", "heading"), None, (self.camera, 2), (self.person, 1)))
        layout.addWidget(note(request.get("reason") or "在各机位找到同一次快速上下运动。点击人物框选人，点击关节切换同步点。"))
        layout.addWidget(box((view, 1), side, gap=16), 1)
        layout.addWidget(line())
        layout.addWidget(box((self.status, 1), self.cancel, self.next))
        self.resize(890, 590)
        self._points_changed()
        self._change_camera(0)

    def _release(self, *_):
        self.delay.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _change_camera(self, index):
        import cv2

        self._release()
        self.cam = index
        self.decoded = None
        self.image.image = QImage()
        self.image.update()
        self.next.setEnabled(False)
        self.person.clear()
        try:
            key = self.request["cameras"][index]
            video, self.files = inputs(self.request["project_dir"], key)
            self.cap = cv2.VideoCapture(str(video))
            if not self.cap.isOpened():
                raise ValueError("无法读取工作录像，请检查文件。")
            record = self.records[index]
            center = record[0] if record else self.request["centers"][index]
            self.radius.setText(str(record[2] if record else self.request["radius"]))
            self.pending_person = record[1] if record else None
            with QSignalBlocker(self.timeline):
                self.timeline.setRange(min(self.files), max(self.files))
                self.timeline.setValue(center)
            self._seek(center)
            self.delay.stop()
            self._decode()
            self.next.setText(
                "开始同步" if all(v or i == index for i, v in enumerate(self.records)) else "下一机位"
            )
        except (ValueError, OSError, cv2.error) as exc:
            self.status.setText(str(exc) if isinstance(exc, ValueError) else "无法读取识别结果或工作录像。")

    def _step(self, direction):
        self.timeline.setValue(self.timeline.value() + direction)

    def _seek(self, frame):
        self.time.setText(f"{frame / self.request['fps']:.4f}")
        self.frame.setText(f"第 {frame} 帧")
        self.next.setEnabled(False)
        self.delay.start()

    def _jump(self):
        try:
            frame = round(float(self.time.text()) * self.request["fps"])
            if not self.timeline.minimum() <= frame <= self.timeline.maximum():
                raise ValueError
            if frame != self.timeline.value():
                self.timeline.setValue(frame)
            elif self.decoded == frame:
                self._person_changed()
        except (ValueError, OverflowError):
            self.status.setText("请填写当前识别区间内的秒数。")
            self.next.setEnabled(False)

    def _decode(self):
        import cv2

        n = self.timeline.value()
        old = self.person.currentData()
        self.decoded = None
        self.image.people = {}
        self.image.image = QImage()
        self.image.update()
        self.person.clear()
        self.next.setEnabled(False)
        try:
            if self.cap is None or n not in self.files:
                raise ValueError
            if round(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != n:
                if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, n):
                    raise ValueError
            ok, frame = self.cap.read()
            if not ok or abs(self.cap.get(cv2.CAP_PROP_POS_FRAMES) - n - 1) > 0.5:
                raise ValueError
            h, w = frame.shape[:2]
            self.image.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy()
            self.image.people = people_at(self.files[n], self.request["points"], self.request["confidence"])
            self.decoded = n
        except (ValueError, OSError, cv2.error):
            self.status.setText("本帧的录像与识别结果无法对应，请换一帧。")
            return
        for person in self.image.people:
            self.person.addItem(f"人物 {person + 1}", person)
        if self.pending_person is not None:
            old, self.pending_person = self.pending_person, None
        if old is not None or len(self.image.people) > 1:
            self.person.setCurrentIndex(self.person.findData(old) if old is not None else -1)
        self.person.setPlaceholderText("选择人物")
        self._person_changed()

    def _person_changed(self):
        self.image.person = self.person.currentData()
        self.image.update()
        valid = self.image.person in self.image.people and self.decoded == self.timeline.value()
        self.next.setEnabled(valid)
        self.status.setText("" if valid else "请选择人物。" if self.image.people else "未识别到人物，请换一帧。")

    def _pick(self, person, name):
        self.person.setCurrentIndex(self.person.findData(person))
        if name:
            item = self.items[name]
            item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)
            self.points.scrollToItem(item)

    def _points_changed(self):
        self.image.selected = {name for name, item in self.items.items() if item.checkState() == Qt.Checked}
        self.keys_summary.setText(f"同步关节 · {len(self.image.selected)}")
        self.image.update()

    def _all(self, enabled):
        with QSignalBlocker(self.points):
            for item in self.items.values():
                item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        self._points_changed()

    def advance(self):
        if self.decoded != self.timeline.value():
            return
        try:
            radius = float(self.radius.text())
            if not math.isfinite(radius) or radius * self.request["fps"] < 2:
                raise ValueError
        except ValueError:
            self.status.setText("请填写有效的搜索秒数，至少覆盖两帧。")
            return
        person = self.person.currentData()
        if not self.image.selected.intersection(self.image.people.get(person, {})):
            self.status.setText("请为该人物选择至少一个当前可见的关节。")
            return
        self.records[self.cam] = (self.decoded, person, radius)
        if None in self.records:
            self.camera.setCurrentIndex(self.records.index(None))
            return
        reply = {k: list(col) for k, col in zip(("frames", "people", "radii"), zip(*self.records))}
        reply["selected"] = [name for name in self.items if name in self.image.selected]
        try:
            validate_response(self.request, reply)
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.result_data = reply
        self._release()
        self.accept()

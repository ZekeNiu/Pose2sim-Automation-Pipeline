"""Native frame and person-addressable 2D keypoint review."""

from __future__ import annotations

import math
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QObject,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QListView,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import paths
from .analysis_run import run_analysis
from .inline_panel import present_inline
from .lab_projects import fresh, videos
from .lab_ui import (
    Task,
    box,
    btn,
    check,
    col,
    combo,
    confirm,
    help_btn,
    label,
    line,
    note,
    scroll,
    text_input,
)
from .pose_editor import ALIGNED, EMPTY, PENDING, Review, Session, has_poses
from .runner import PipelineRunner

WORDS = {
    "Nose": "鼻尖",
    "Eye": "眼",
    "Ear": "耳",
    "Shoulder": "肩",
    "Elbow": "肘",
    "Wrist": "腕",
    "Hip": "髋",
    "Knee": "膝",
    "Ankle": "踝",
    "Head": "头",
    "Neck": "颈",
    "BigToe": "大趾",
    "SmallToe": "小趾",
    "Heel": "足跟",
    "MidHip": "双髋中点",
    "Pelvis": "骨盆",
    "Thumb": "拇指",
    "Index": "食指",
    "Pinky": "小指",
    "Middle": "中指",
    "Ring": "无名指",
}


def _name(name):
    if name[:1] in ("L", "R") and name[1:] in WORDS:
        return ("左" if name[0] == "L" else "右") + WORDS[name[1:]]
    return WORDS.get(name, name)


def _help():
    path = paths.CODE_ROOT / "docs" / "标点校对.md"
    return (
        path.read_text(encoding="utf-8")
        if path.is_file()
        else "单击选中，拖动修改。先选点名，再点「补点」或「重定位」并单击画面。滚轮缩放，右键平移。"
    )


def _warn(parent, text):
    alert = QMessageBox(QMessageBox.Warning, "关键点校对", str(text), parent=parent)
    alert.setTextFormat(Qt.PlainText)
    alert.addButton("知道了", QMessageBox.AcceptRole)
    alert.exec()


class Problems(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.items = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and index.row() < len(self.items):
            row = self.items[index.row()]
            if role == Qt.DisplayRole:
                return row[0]
            if role == Qt.UserRole:
                return row[1]

    def replace(self, items):
        self.beginResetModel()
        self.items = items
        self.endResetModel()


class FrameView(QWidget):
    selected = Signal(int)
    placed = Signal(int, float, float)
    placingChanged = Signal(bool)
    activated = Signal()

    def __init__(self, thumbnail=False):
        super().__init__()
        self.thumbnail = thumbnail
        self.setMinimumSize(80, 60) if thumbnail else self.setMinimumSize(280, 250)
        self.setCursor(Qt.PointingHandCursor if thumbnail else Qt.ArrowCursor)
        self.image = QImage()
        self.points = np.empty((0, 3))
        self.links = []
        self.active = 0
        self.suspect = set()
        self.edited = set()
        self.proposed = None
        self.description = ""
        self.highlight = False
        self.editable = False
        self.placing = False
        self.anchor = self.preview = self.hand = None
        self.reset()

    def reset(self):
        self.pan = QPointF()
        self.zoom = 1.0
        self.cancel_edit()
        self.update()

    def set_placing(self, enabled):
        self.anchor = self.preview = self.hand = None
        if enabled != self.placing:
            self.placing = enabled
            self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
            self.placingChanged.emit(enabled)
        self.update()

    def cancel_edit(self):
        if self.anchor is not None or self.placing or self.hand is not None:
            self.set_placing(False)
            return True
        return False

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self.cancel_edit()
        super().changeEvent(event)

    def resizeEvent(self, event):
        self.cancel_edit()
        super().resizeEvent(event)

    def bounds(self):
        w = max(1, self.image.width())
        h = max(1, self.image.height())
        scale = min(self.width() / w, self.height() / h) * self.zoom
        origin = QPointF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2) + self.pan
        return origin, scale

    def screen(self, x, y):
        origin, scale = self.bounds()
        return origin + QPointF(x * scale, y * scale)

    def pixel(self, pos):
        origin, scale = self.bounds()
        p = (QPointF(pos) - origin) / scale
        if 0 <= p.x() < self.image.width() and 0 <= p.y() < self.image.height():
            return p

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#f1f1ee"))
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            if self.image.isNull():
                p.setPen(QColor("#817f76"))
                p.drawText(self.rect(), Qt.AlignCenter, "无对应帧")
            else:
                origin, scale = self.bounds()
                p.drawImage(
                    QRectF(origin.x(), origin.y(), self.image.width() * scale, self.image.height() * scale),
                    self.image,
                )
                xy = {
                    i: origin + QPointF(float(x) * scale, float(y) * scale)
                    for i, (x, y, c) in enumerate(self.points)
                    if c > 0 and (x != 0 or y != 0)
                }
                if self.preview is not None:
                    xy[self.active] = self.preview
                if not self.thumbnail:
                    if self.proposed is not None:
                        pt = self.screen(*self.proposed)
                        p.setPen(QPen(QColor("#8cf0b3"), 2, Qt.DashLine))
                        p.drawEllipse(pt, 8, 8)
                    for color, size in (("#80252721", 3), ("#fffdf6", 1.3)):
                        p.setPen(QPen(QColor(color), size))
                        for a, b in self.links:
                            if a in xy and b in xy:
                                p.drawLine(xy[a], xy[b])
                for i, pt in xy.items():
                    if self.thumbnail and i != self.active:
                        continue
                    color = "#f4a23a" if i in self.suspect else "#fffdf3"
                    if i in self.edited:
                        color = "#8cf0b3"
                    p.setPen(QPen(QColor("#272720"), 1.5))
                    p.setBrush(QColor(color))
                    p.drawEllipse(pt, 4 if i == self.active else 3, 4 if i == self.active else 3)
                if self.active in xy:
                    for color, width in (("#26261e", 3), ("#ffe1a3", 1.7)):
                        p.setPen(QPen(QColor(color), width))
                        p.setBrush(Qt.NoBrush)
                        r = 7 if self.thumbnail else 10
                        p.drawEllipse(xy[self.active], r, r)
            if self.description:
                rect = QRectF(7, 7, p.fontMetrics().horizontalAdvance(self.description) + 16, 24)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#bf23241f"))
                p.drawRoundedRect(rect, 6, 6)
                p.setPen(Qt.white)
                p.drawText(rect, Qt.AlignCenter, self.description)
            if self.highlight:
                p.setPen(QPen(QColor("#33332e"), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRect(self.rect().adjusted(1, 1, -1, -1))

    def mousePressEvent(self, event):
        if self.thumbnail:
            self.activated.emit()
            return
        if event.button() == Qt.RightButton:
            self.cancel_edit()
            self.hand = event.position()
            return
        if event.button() != Qt.LeftButton or self.hand is not None or not self.editable:
            return
        pos = event.position()
        if self.pixel(pos) is None:
            self.cancel_edit()
            return
        if self.placing:
            self.anchor = pos
            return
        hits = []
        for i, (x, y, c) in enumerate(self.points):
            if c > 0 and (x or y):
                d = self.screen(float(x), float(y)) - pos
                distance = math.hypot(d.x(), d.y())
                if distance <= 9:
                    hits.append((distance, i != self.active, i))
        if not hits:
            return
        _, _, index = min(hits)
        self.active = index
        self.selected.emit(index)
        # Selecting a different point refreshes the editor synchronously.
        # Arm the gesture afterwards, with the pointer offset intact.
        self.anchor = pos
        self.update()

    def _target(self, pos):
        if not self.rect().contains(pos.toPoint()) or self.pixel(pos) is None:
            return None
        delta = pos - self.anchor
        crossed = delta.manhattanLength() >= QApplication.startDragDistance()
        if self.placing:
            return None if crossed else pos
        if (self.preview is None and not crossed) or delta.isNull():
            return None
        target = self.screen(*self.points[self.active, :2]) + delta
        return target if self.pixel(target) is not None else None

    def mouseMoveEvent(self, event):
        if self.hand is not None:
            self.pan += event.position() - self.hand
            self.hand = event.position()
            self.update()
        elif self.anchor is not None:
            self.preview = self._target(event.position())
            if self.placing and self.preview is None:
                self.cancel_edit()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            self.hand = None
        if event.button() != Qt.LeftButton or self.anchor is None:
            return
        target = self._target(event.position())
        self.cancel_edit()
        if self.editable and target is not None:
            p = self.pixel(target)
            if p is not None:
                self.placed.emit(self.active, p.x(), p.y())

    def wheelEvent(self, event):
        if self.thumbnail or self.anchor is not None or self.hand is not None:
            return
        pos = self.pixel(event.position())
        if pos is not None:
            self.zoom = min(16.0, max(1.0, self.zoom * 1.2 ** (event.angleDelta().y() / 120)))
            self.pan += event.position() - self.screen(pos.x(), pos.y())
            if self.zoom == 1:
                self.pan = QPointF()
            self.update()


class Editor(QDialog):
    def __init__(self, host, session: Session, review: Review):
        super().__init__(host)
        self.session = session
        self.review = review
        self.pending_mode = None
        self.revision = None
        self.saved_action = "已另存"
        self.analyze = False
        self.job = None
        self.runner = None
        self.stale = False
        self.caps = {}
        self.cache = {}
        self.setWindowTitle("关键点校对 · " + session.trial.name)
        self.resize(1210, 810)
        self.setMinimumSize(730, 420)
        self.view = FrameView()
        self.view.links = session.lines
        self.view.selected.connect(self.select_kp)
        self.view.placed.connect(self.place)
        from .lab_trial_view import display_views
        self.camera_titles = display_views(session.trial, len(session.clips))
        self.cameras = combo([(name, i) for i, name in enumerate(self.camera_titles)])
        self.names = [_name(n) for n in session.names]
        self.kp = combo([(f"{i:02}   {v}", i) for i, v in enumerate(self.names)])
        self.person = combo([(f"人物 {i + 1}", i) for i in range(session.person_count)])
        self.person.setEnabled(session.person_count > 1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(session.numbers) - 1)
        self.number = QSpinBox()
        self.number.setRange(session.numbers[0], session.numbers[-1])
        self.number.setValue(session.numbers[0])
        self.number.setKeyboardTracking(False)
        self.number.setButtonSymbols(QSpinBox.NoButtons)
        self.number.setMinimumWidth(70)
        self.number.setPrefix("帧  ")
        self.clock = label("", "status")
        self.timeline = QTimer(self)
        self.timeline.setSingleShot(True)
        self.timeline.timeout.connect(self.render)
        self.undo_btn = btn("撤销", lambda: self.history(False))
        self.redo_btn = btn("重做", lambda: self.history(True))
        self.place_btn = btn("补点", None)
        self.place_btn.setCheckable(True)
        self.place_btn.setToolTip("在画面上单击一次，放置所选点。按 Esc 取消。")
        self.place_btn.toggled.connect(self.view.set_placing)
        self.view.placingChanged.connect(self.placement_changed)
        self.erase = btn("标为缺失", self.clear)
        self.copy_guess = btn("采用交叉建议", self.use_suggestion)
        self.coords = label("", "status")
        self.status = label("", "status", True)
        self.result_label = label("", "heading")
        self.detail = note("")
        self.rule = combo(["全部提示", "低置信度", "跳变", "机位分歧", "缺失", "疑似左右互换",
                           "三维体段长度", "无原片", "未检出人物", "人物未匹配", "已修改"])
        self.problems = Problems(self)
        self.items = QListView()
        self.items.setModel(self.problems)
        self.items.setStyleSheet(
            "QListView{border:none;outline:none;background:white;}"
            "QListView::item{padding:7px 5px;border-radius:5px;}QListView::item:selected{background:#e8e8e3;color:#262724;}"
            "QListView::item:hover{background:#f4f4f1;}"
        )
        self.items.setUniformItemSizes(True)
        self.items.setMinimumHeight(72)
        self.scan_btn = btn("重新检查", self.scan)
        self.confidence = self._limit(0.4, "")
        self.percent = self._limit(9.0, " %")
        self.use_calib = check("已核实原图与标定坐标一致")
        self.use_calib.setVisible(
            bool(session.calibration_note and session.can_analyze and session.layer == ALIGNED)
        )
        self.save_btn = btn("另存校对版", lambda: self.save(False), "save")
        self.update_btn = btn("保存校对版", lambda: self.update_revision(False))
        self.update_btn.setVisible(session.can_update)
        self.update_btn.setToolTip("保存到当前校对版，保留上一版点位和历史结果。Ctrl+S")
        self.restore_btn = btn("恢复上一版", lambda: self.update_revision(True), kind="flat")
        self.restore_btn.setVisible(session.can_update and bool(session.revision_info.get("previous")))
        self.restore_btn.setToolTip("恢复前一次保存的点位。需要先另存或撤销尚未保存的修改。")
        self.rebuild_btn = btn("另存并分析", lambda: self.save(True), "play", True)
        self.rebuild_btn.setToolTip(session.calibration_note or "使用校对后的关键点继续三维分析")
        self.dismiss = btn("关闭", self.reject)
        self.mini = []
        for i, c in enumerate(session.clips):
            ref = FrameView(True)
            ref.description = f"{i + 1:02}"
            ref.setToolTip(self.camera_titles[i])
            ref.activated.connect(lambda i=i: self.cameras.setCurrentIndex(i))
            self.mini.append(ref)
        self.mini_panel = col(*[(w, 1) for w in self.mini], gap=6)
        self.mini_panel.setFixedWidth(120)
        self.mini_panel.setVisible(1 < len(self.mini) <= 6)
        side = col(
            box(label("点位", "heading"), (self.kp, 1), self.place_btn, gap=10),
            self.coords,
            box(self.erase, self.copy_guess, None),
            line(),
            box(self.result_label, None, self.rule),
            (self.items, 1),
            self.detail,
            self.use_calib,
            box(label("置信度", "muted"), (self.confidence, 1), label("偏差", "muted"), (self.percent, 1)),
            box(btn("恢复默认", self.defaults, kind="flat"), None, self.scan_btn),
            gap=8,
            margins=(12, 1, 0, 1),
        )
        side = scroll(side)
        side.setMinimumWidth(300)
        main = col(
            (box(self.mini_panel, (self.view, 1), gap=6), 1),
            box(
                btn("", lambda: self.step(-1), "prev"),
                self.number,
                btn("", lambda: self.step(1), "next"),
                (self.slider, 1),
                self.clock,
                gap=6,
            ),
            gap=10,
            margins=(0, 0, 12, 0),
        )
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1)
        split.addWidget(main)
        split.addWidget(side)
        split.setChildrenCollapsible(False)
        split.setSizes([815, 350])
        raw_btn = btn("原始全帧", lambda: self.switch("raw"))
        raw_btn.setVisible(session.layer == ALIGNED)
        caption = "已匹配人物" if session.layer == ALIGNED else "原始全帧"
        self.content = col(
            box(
                label("关键点校对", "heading"),
                help_btn(self, "关键点校对", _help),
                label(caption, "muted"),
                None,
                (self.cameras, 1),
                (self.person, 1),
                raw_btn,
                btn("重新识别", lambda: self.switch("detect")),
                btn("复位", self.view.reset),
                gap=8,
            ),
            (split, 1),
            line(),
            box(
                self.undo_btn, self.redo_btn, self.restore_btn, (self.status, 1),
                self.dismiss, self.update_btn, self.save_btn, self.rebuild_btn, gap=8,
            ),
            gap=9,
        )
        self.progress = label("", "status")
        self.abort = btn("取消", self.cancel_task)
        self.progress_box = box((self.progress, 1), self.abort)
        self.progress_box.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.content, 1)
        layout.addWidget(self.progress_box)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
        self.cameras.currentIndexChanged.connect(self.camera_changed)
        self.kp.currentIndexChanged.connect(self.overlay)
        self.person.currentIndexChanged.connect(self.person_changed)
        self.slider.valueChanged.connect(self.seek)
        self.number.valueChanged.connect(self.seek_number)
        self.items.clicked.connect(self.goto_item)
        self.items.activated.connect(self.goto_item)
        self.rule.currentIndexChanged.connect(self.fill)
        self.confidence.valueChanged.connect(self.mark_stale)
        self.percent.valueChanged.connect(self.mark_stale)
        self.use_calib.toggled.connect(self.scan)
        for key, action in (
            ("Ctrl+Z", self.undo_btn.click),
            ("Ctrl+Y", self.redo_btn.click),
            ("Ctrl+S", self.update_btn.click if session.can_update else self.save_btn.click),
            ("Delete", self.erase.click),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
        ):
            QShortcut(QKeySequence(key), self, activated=action)
        self.fill()
        self.render()

    def _limit(self, value, suffix):
        spin = QDoubleSpinBox()
        spin.setRange(0.01 if suffix else 0.0, 100 if suffix else 1.0)
        spin.setSuffix(suffix)
        spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        spin.setDecimals(1 if suffix else 2)
        spin.setSingleStep(1 if suffix else 0.05)
        spin.setValue(value)
        return spin

    def defaults(self):
        self.confidence.setValue(0.4)
        self.percent.setValue(9.0)
        self.scan()

    def current(self):
        return (
            self.cameras.currentIndex(),
            self.session.numbers[self.slider.value()],
            self.person.currentIndex(),
            self.kp.currentIndex(),
        )

    def select_kp(self, kp):
        self.kp.setCurrentIndex(kp)

    def _frame(self, camera, number):
        clip = self.session.clips[camera]
        if self.session.source_frame(camera, number) == -1:
            return QImage()
        n = number + clip.offset
        if camera in self.cache and self.cache[camera][0] == n:
            return self.cache[camera][1]
        if not (0 <= n < clip.count):
            return QImage()
        if camera not in self.caps:
            self.caps[camera] = cv2.VideoCapture(str(clip.video))
        cap = self.caps[camera]
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != n and not cap.set(cv2.CAP_PROP_POS_FRAMES, n):
            return QImage()
        ok, img = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != n + 1:
            return QImage()
        h, w = img.shape[:2]
        decoded = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888).copy()
        self.cache[camera] = (n, decoded)
        return decoded

    def render(self):
        self.timeline.stop()
        cam, n, person, kp = self.current()
        self.view.image = self._frame(cam, n)
        clip = self.session.clips[cam]
        source = self.session.source_frame(cam, n)
        original = "" if source is None else (" · 无原片" if source == -1 else f" · 原片第 {source + 1} 帧")
        self.view.description = f"{self.camera_titles[cam]}    工作帧 {n + clip.offset}{original}"
        self.clock.setText(
            f"{(n + clip.offset) / clip.fps:.3f} s" if clip.fps > 0 and not self.view.image.isNull() else ""
        )
        for i, v in enumerate(self.mini):
            if not self.mini_panel.isHidden():
                v.image = self._frame(i, n)
                v.highlight = i == cam
        self.overlay()

    def overlay(self):
        cam, n, person, kp = self.current()
        if self.timeline.isActive():
            return
        self.view.cancel_edit()
        self.view.active = kp
        self.view.points = self.session.points(cam, n, person)
        self.view.edited = {
            k for k in range(self.session.width)
            if (cam, n, person, k) in self.session.edits or (cam, n, person, k) in self.session.saved_keys
        }
        self.view.suspect = {
            k for k in range(self.session.width) if (cam, n, person, k) in self.review.problems
        }
        self.view.proposed = None if self.stale else self.review.suggestions.get(self.current())
        available = self.session.available(cam, n, person) and not self.view.image.isNull()
        self.view.editable = available
        self.view.update()
        for i, v in enumerate(self.mini):
            if not self.mini_panel.isHidden():
                v.points = self.session.points(i, n, person)
                v.active = kp
                v.update()
        x, y, c = self.view.points[kp]
        if kp in self.view.edited:
            desc = "人工标注" if c > 0 else "人工标记缺失"
        else:
            desc = f"置信度  {c:.2f}" if c > 0 else "未检测"
        if self.session.source_frame(cam, n) == -1:
            desc = "此时刻没有对应原片，无法补点"
        elif not available:
            desc = "没有可核对的原片帧或人物"
        self.coords.setText((f"X  {x:.1f}     Y  {y:.1f}      " if c and available else "") + desc)
        self.place_btn.setEnabled(available)
        self.place_btn.setText("重定位" if c > 0 else "补点")
        self.erase.setEnabled(available and bool(c > 0))
        self.copy_guess.setEnabled(available and self.view.proposed is not None)
        self.undo_btn.setEnabled(bool(self.session.history))
        self.redo_btn.setEnabled(bool(self.session.redo_stack))
        self.save_btn.setEnabled(bool(self.session.edits) or self.session.mode == "detect")
        self.update_btn.setEnabled(self.session.can_update and bool(self.session.edits))
        self.restore_btn.setEnabled(not self.session.edits)
        self.rebuild_btn.setEnabled(
            self.session.can_analyze and (self.session.mode != "blank" or bool(self.session.edits))
        )
        self.update_status()

    def placement_changed(self, enabled):
        self.place_btn.setChecked(enabled)
        action = "重定位" if self.view.points[self.view.active, 2] > 0 else "补点"
        self.place_btn.setText("取消" if enabled else action)
        self.update_status()

    def update_status(self):
        cam, n, _, _ = self.current()
        if self.session.source_frame(cam, n) == -1:
            text = "请查看相邻帧或核对视频同步。"
        elif self.view.placing:
            text = f"单击画面放置「{self.names[self.view.active]}」，Esc 取消"
        elif self.session.edits:
            text = f"已修改 {len(self.session.edits)} 个点"
        elif self.session.layer == ALIGNED and not self.view.editable:
            text = "该帧人物未匹配，可切换至原始全帧补点。"
        else:
            text = ""
        self.status.setText(text)

    def history(self, redo):
        key = self.session.undo(redo)
        if key is not None:
            self.mark_stale()
            self.goto(key)
            self.fill()

    def place(self, kp, x, y, confidence=1.0):
        if self.timeline.isActive() or not self.view.editable:
            return
        try:
            self.session.change((*self.current()[:3], kp), (x, y, confidence))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.mark_stale()
        self.overlay()
        if self.rule.currentText() == "已修改":
            self.fill()

    def use_suggestion(self):
        if self.view.proposed and not self.stale:
            self.place(self.current()[3], *self.view.proposed)

    def clear(self):
        self.place(self.current()[3], *EMPTY)

    def mark_stale(self):
        self.stale = True
        self.view.proposed = None
        self.copy_guess.setEnabled(False)
        self.detail.setText("已修改点位或阈值，重新检查可刷新提示。")
        self.view.update()

    def camera_changed(self):
        self.view.reset()
        self.render()

    def person_changed(self):
        self.review = Review({}, "", {})
        self.fill()
        self.overlay()
        self.scan()

    def step(self, delta):
        if self.job is None:
            self.slider.setValue(self.slider.value() + delta)

    def seek_number(self, number):
        index = int(np.searchsorted(self.session.numbers, number))
        self.slider.setValue(min(index, self.slider.maximum()))
        self.seek(self.slider.value())

    def seek(self, index):
        self.number.blockSignals(True)
        self.number.setValue(self.session.numbers[index])
        self.number.blockSignals(False)
        self.view.editable = False
        self.view.cancel_edit()
        self.place_btn.setEnabled(False)
        self.erase.setEnabled(False)
        self.copy_guess.setEnabled(False)
        self.timeline.start(24 if self.slider.isSliderDown() else 0)

    def goto_item(self, index):
        key = index.data(Qt.UserRole)
        if key:
            self.goto(key)

    def goto(self, key):
        cam, n, person, kp = key
        self.cameras.setCurrentIndex(cam)
        self.kp.setCurrentIndex(kp)
        self.slider.setValue(self.session.index[n])
        self.person.setCurrentIndex(person)
        self.render()

    def fill(self):
        choice = self.rule.currentText()
        show_edits = choice == "已修改"
        items = []
        if show_edits:
            rows = [(key, key[1], "已修改") for key in sorted(self.session.edits, key=lambda k: (k[1], k[0]))]
        else:
            rows = self.review.intervals(choice)
        for key, end, reason in rows:
            cam, n, person, kp = key
            if person != self.person.currentIndex():
                continue
            span = f"{n}–{end}" if n != end else str(n)
            part = "" if not show_edits and key in self.review.gaps else self.names[kp] + " · "
            view = "3D" if reason == "三维体段长度" else f"{cam + 1:02}"
            title = f"{view}    帧 {span}    {part}{reason}"
            items.append((title, key))
        self.problems.replace(items)
        self.result_label.setText(("修改" if show_edits else "待复核片段") + f"  {len(items)}")
        if not self.stale:
            self.detail.setText(" · ".join(t for t in (self.session.notice, self.review.note) if t))

    def background(self, work, then, caption, runner=None):
        if self.job:
            return
        self.content.setEnabled(False)
        self.progress.setText(caption)
        self.progress_box.show()
        self.abort.setVisible(runner is not None)
        self.payload = None
        self.problem = ""
        self.runner = runner
        self.done_callback = then
        self.job = Task(self, work)
        self.job.result.connect(self.on_result)
        self.job.error.connect(self.on_problem)
        self.job.log.connect(self.progress.setText)
        self.job.finished.connect(self.finished_job)
        self.job.start()

    def on_result(self, result):
        self.payload = result

    def on_problem(self, msg):
        self.problem = msg

    def cancel_task(self):
        if self.runner is not None:
            self.runner.cancel()

    def finished_job(self):
        self.job.deleteLater()
        self.job = None
        self.runner = None
        self.content.setEnabled(True)
        self.progress_box.hide()
        if self.problem:
            _warn(self, self.problem)
        else:
            self.done_callback(self.payload)

    def scan(self):
        if self.job is not None:
            return
        person = self.person.currentIndex()
        threshold = self.confidence.value()
        limit = self.percent.value()
        allow = self.use_calib.isChecked()

        def done(result):
            self.review = result
            self.stale = False
            self.fill()
            self.overlay()

        self.background(
            lambda log: self.session.inspect(person, threshold, limit, limit, allow_mismatch=allow),
            done,
            "正在检查关键点…",
        )

    def switch(self, mode):
        if self.session.edits and not confirm(self, "切换校对来源", "切换来源将放弃尚未另存的修改。是否继续？"):
            return
        if mode == "detect" and not confirm(
            self, "重新识别", "在临时副本中从首帧开始识别，不改变本次录像和已有结果。是否继续？"
        ):
            return
        self.pending_mode = mode
        self.accept()

    def save(self, analyze):
        if self.job is not None:
            return
        if analyze and not self.session.can_analyze:
            _warn(self, self.session.calibration_note or "三维分析至少需要两个机位。")
            return
        if analyze and self.session.calibration_note and not self.use_calib.isChecked():
            if not confirm(
                self,
                "核对标定",
                self.session.calibration_note
                + "。请确认原有标定仍适用，否则仅另存关键点。是否沿用原标定继续？",
            ):
                return
        default = (
            self.session.trial.name[:49]
            + "_校对_"
            + datetime.now().strftime("%m%d_%H%M%S")
        )
        name, ok = text_input(self, "另存校对版，保留原项目", "新项目名称", text=default)
        if not ok:
            return
        try:
            folder = self.session.project.relative_to(paths.PROJECTS_DIR).parent
            name = (folder / paths.project_leaf(name)).as_posix()
            fresh(name)
        except (ValueError, FileExistsError) as exc:
            _warn(self, exc)
            return
        runner = PipelineRunner()

        def saved(w):
            self.revision = w
            self.analyze = analyze
            self.accept()

        self.background(lambda log: self.session.save(name, runner, log), saved, "正在保存…", runner)

    def update_revision(self, restore):
        if self.job is not None:
            return
        caption = "恢复上一版" if restore else "保存校对版"
        action = "恢复上一版点位" if restore else "保存到当前校对版"
        if not confirm(
            self, caption, f"{action}，保留当前点位备份。旧的下游结果将归档，需要重新分析。是否继续？"
        ):
            return

        def saved(w):
            self.saved_action = "已恢复上一版" if restore else "已保存"
            self.revision = w
            self.accept()

        self.background(
            lambda log: self.session.update_revision(restore=restore, log=log),
            saved,
            "正在核对并保存点位…",
        )

    def release(self):
        self.timeline.stop()
        for cap in self.caps.values():
            cap.release()
        self.caps.clear()
        self.session.close()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.view.cancel_edit():
            return
        super().keyPressEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.ActivationChange and not self.isActiveWindow():
            self.view.cancel_edit()
        super().changeEvent(event)

    def reject(self):
        if self.job is not None:
            return
        if self.session.edits and not confirm(self, "关闭校对", "尚有修改未另存。要放弃这些修改吗？"):
            return
        super().reject()

    def closeEvent(self, event):
        if self.job:
            event.ignore()
        else:
            super().closeEvent(event)


class _EditorGuard(QObject):
    """Use the desktop's task guard for the lifetime of the editing transaction."""

    def __init__(self, host, form):
        super().__init__(form)
        self.host, self.form = host, form
        host.set_busy(True)
        host.point_editor = form
        host.installEventFilter(self)
        present_inline(host.pages, form)
        form.finished.connect(self.finish)

    def finish(self, *_):
        self.host.removeEventFilter(self)
        self.host.point_editor = None
        self.host.set_busy(False)

    def eventFilter(self, watched, event):
        if watched is self.host and event.type() == QEvent.Close and not self.form.close():
            event.ignore()
            return True
        return False


def choose_source(host, trial, reason=""):
    form = QDialog(host)
    body = QVBoxLayout(form)
    body.addStretch()
    body.addWidget(label("准备关键点", "heading"))
    body.addWidget(note(reason or "当前试次尚未识别关键点。"))
    body.addWidget(note("在独立副本中识别全部帧，或从空白开始逐点标注。"))
    body.addWidget(box(btn("返回", form.reject), None,
                       btn("空白标注", lambda: form.done(2)),
                       btn("识别全部帧", form.accept, primary=True)))
    body.addStretch()
    form.guard = _EditorGuard(host, form)
    form.finished.connect(lambda result: open_editor(host, "detect" if result == 1 else "blank")
                          if result in (1, 2) and host.trial == trial else None)


def open_editor(host, mode=None):
    """Called from the video page and the analysis toolbar."""
    if host.busy or host.studio.playing:
        host.message("请先暂停播放或等待当前任务完成。")
        return
    w = host.need()
    trial = host.trial
    if not trial or not videos(trial):
        host.alert("请先导入录像并选择试次。")
        return
    if mode is None:
        if not has_poses(trial):
            choose_source(host, trial)
            return
        mode = "best"
    if not mode:
        return
    settings = None
    if not (w.project_dir / "Config.toml").exists() and not (trial / "Config.toml").exists():
        try:
            settings = host.setup.read()
        except ValueError as exc:
            host.alert(f"当前试次还没有配置，请先核对参数。{exc}")
            return
    skip = host.setup.skip.isChecked()
    runner = PipelineRunner()

    def load(log):
        log("正在核对机位、帧号和二维姿态…")
        try:
            session = Session(w.project_dir, trial, mode=mode, settings=settings, runner=runner, log=log)
        except ValueError as exc:
            if mode in ("raw", "best") and not (trial / PENDING).exists():
                return str(exc)
            raise
        if runner.cancelled:
            session.close()
            return None
        log("正在检查低置信度、位移跳变和可用的机位证据…")
        report = session.inspect(0)
        if runner.cancelled:
            session.close()
            return None
        return session, report

    def loaded(result):
        if result is None:
            host.message("已取消关键点检查。")
            return
        if isinstance(result, str):
            choose_source(host, trial, result)
            return
        session, review = result
        if session.recovery_note:
            _warn(host, session.recovery_note)
        host.message("关键点检查完成。")
        dialog = Editor(host, session, review)
        dialog.guard = _EditorGuard(host, dialog)
        dialog.finished.connect(lambda *_: finished(dialog))

    def finished(dialog):
        dialog.release()
        if dialog.pending_mode:
            open_editor(host, dialog.pending_mode)
        elif dialog.revision is not None:
            new_project = dialog.revision
            host.choose_name(new_project.name)
            if not dialog.analyze:
                host.message(f"{dialog.saved_action} {new_project.name}。在分析页可从校对结果继续三维分析。")
                return
            job = PipelineRunner()
            if hasattr(host, "sync_bridge"):
                host.sync_bridge.attach(job)
            host.section(0)
            host.console.show()

            def complete(committed):
                host.console.hide()
                host.reload_project()
                if not committed:
                    host.message("已停止计算，已保存的校对点保持不变。")
                    return
                host.section(3)
                host.message("校对版分析完成，已切换到独立试次。")

            host.run_task(
                lambda log: run_analysis(new_project, job, log, skip=skip, full=True),
                complete,
                cancel=job.cancel,
            )

    host.run_task(load, loaded, cancel=runner.cancel)

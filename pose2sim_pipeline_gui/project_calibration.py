"""Project calibration inside the existing page. The host owns publication and history."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QSignalBlocker, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog,
    QPlainTextEdit,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .inline_panel import present_inline
from .lab_ui import box, btn, check, col, combo, confirm, label, line, note, tabs
from .project_calibration_data import (
    Frame,
    _stamp,
    auto_points,
    import_parameters,
    objects,
    read_project,
    solve,
    target,
)
from .realtime_calibration import _ReferenceImage, _Solve


class PointView(_ReferenceImage):
    placed = Signal(float, float)
    back = Signal()

    def __init__(self):
        super().__init__()
        self.panning = None
        self.active = 0
        self.projections = None
        self.setToolTip("左键标点，滚轮缩放，按住右键平移，右击撤销")
        self.setMinimumSize(300, 245)

    def reset(self):
        self.zoom, self.pan = 1.0, QPointF()
        self.update()

    def frame_board(self):
        """Reveal the measured area while leaving the original pixel coordinates intact."""
        marked = np.asarray([v for v in self.points.values() if v is not None])
        if len(marked) < 6 or self.image.isNull():
            return
        self.reset()
        size = np.asarray([self.image.width(), self.image.height()])
        extent = np.ptp(marked, axis=0)
        area = self.area()
        scale = np.asarray([area.width(), area.height()]) / size
        room = np.asarray([self.width(), self.height()]) * 0.68
        self.zoom = max(1.0, min(8.0, float(min(room / np.maximum(1.0, extent * scale)))))
        if self.zoom > 1:
            offset = (size / 2 - (marked.max(axis=0) + marked.min(axis=0) + 1) / 2) * self.zoom * scale
            self.pan = QPointF(*offset)
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#f2f2ef"))
            if self.image.isNull():
                p.setPen(QColor("#565651"))
                p.drawText(self.rect(), Qt.AlignCenter, "请导入标定资料或使用已有参数")
                return
            area = self.area()
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(area, self.image)
            p.setRenderHint(QPainter.Antialiasing)

            def mapped(x, y):
                return QPointF(
                    area.left() + (x + 0.5) * area.width() / self.image.width(),
                    area.top() + (y + 0.5) * area.height() / self.image.height(),
                )

            labels = []
            for i, uv in sorted(self.points.items(), key=lambda pair: pair[0] != self.active):
                if uv is None:
                    continue
                center = mapped(*uv)
                p.setPen(QPen(QColor("#242420"), 1.1))
                p.setBrush(QColor("#f4ae40"))
                radius = 5 if i == self.active else 3
                p.drawEllipse(center, radius, radius)
                if i == self.active or all((center - c).manhattanLength() > 32 for c, _ in labels):
                    labels.append((center, str(i + 1)))
                if self.projections is not None:
                    other = mapped(*self.projections[i])
                    p.setPen(QPen(QColor("#00dbc0"), 2))
                    p.setBrush(Qt.NoBrush)
                    p.drawLine(center, other)
                    p.drawEllipse(other, 6, 6)
            for center, name in labels:
                pos = center + QPointF(6, -6)
                bounds = p.fontMetrics().boundingRect(name).translated(pos.toPoint()).adjusted(-2, -1, 2, 1)
                p.fillRect(bounds, QColor("#c6292926"))
                p.setPen(QColor("#ffffff"))
                p.drawText(pos, name)

    def mousePressEvent(self, event):
        if self.image.isNull():
            return
        if event.button() == Qt.RightButton:
            self.panning = event.position(), self.pan
        elif event.button() == Qt.LeftButton and self.area().contains(event.position()):
            p = event.position() - self.area().topLeft()
            self.placed.emit(
                p.x() * self.image.width() / self.area().width() - 0.5,
                p.y() * self.image.height() / self.area().height() - 0.5,
            )

    def mouseMoveEvent(self, event):
        if self.panning and event.buttons() & Qt.RightButton:
            origin, pan = self.panning
            self.pan = pan + event.position() - origin
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton and self.panning:
            origin, pan = self.panning
            self.panning = None
            if (event.position() - origin).manhattanLength() < 3:
                self.pan = pan
                self.back.emit()


class ProjectCalibrationPanel(QWidget):
    closed = Signal()

    def __init__(
        self, project_dir, settings, apply, parent=None, *, expected_sizes=None, live_candidates=None
    ):
        super().__init__(parent)
        self.project_dir = Path(project_dir)
        self._dirty = False
        self._closed = False
        self._host = None
        self.settings, self.on_apply = settings, apply
        self.frames, self.sizes, self.stamps = [], {}, {}
        self.lenses = self.lens_info = self.proposal = self.pending = self.current = None
        self.history = []
        self.projections = {}
        self.stop = Event()
        self.pages = QStackedWidget()
        self.message = label("", "status", True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.nav, self.buttons = tabs(["采集与选点", "已有参数", "复核"], self.pages.setCurrentIndex)
        self.pages.addWidget(self._marking())
        self.pages.addWidget(self._import_page(live_candidates or []))
        self.pages.addWidget(self._review_page())
        self.cancel = btn("停止识别", self.stop.set)
        self.cancel.hide()
        self.fit = btn("计算标定", self._solve, primary=True)
        self.apply_btn = btn("采用标定", self._apply, primary=True)
        self.confirmed.toggled.connect(self._controls)
        self.pages.currentChanged.connect(self._controls)
        self.exit = btn("返回", self.close, kind="flat")
        body = QVBoxLayout(self)
        body.setContentsMargins(8, 6, 8, 6)
        body.setSpacing(10)
        body.addWidget(box(label("空间标定", "heading"), None, self.nav, self.exit))
        body.addWidget(self.pages, 1)
        body.addWidget(line())
        body.addWidget(box((self.message, 1), self.cancel, self.fit, self.apply_btn))
        self._work(lambda: read_project(self.project_dir, expected_sizes), self._loaded, "正在核对标定资料…")

    def _marking(self):
        self.kind = combo([("内参", "intrinsics"), ("外参", "extrinsics")])
        self.view = combo([])
        self.frame = combo([])
        self.frame.setMinimumWidth(110)
        self.kind.currentIndexChanged.connect(self._views)
        self.view.currentIndexChanged.connect(self._frames)
        self.frame.currentIndexChanged.connect(self._display)
        self.video_frame = QSpinBox()
        self.video_frame.setPrefix("帧 ")
        self.video_frame.setKeyboardTracking(False)
        self.capture = btn("取此帧", self._capture)
        self.order = QSpinBox()
        self.order.setPrefix("点 ")
        self.order.valueChanged.connect(self._point)
        self.info = label("", "status", True)
        self.info.setMinimumHeight(40)
        self.count = label("", "status", True)
        self.preview = PointView()
        self.preview.placed.connect(lambda x, y: self._place((x, y)))
        self.preview.back.connect(self._undo)
        self.auto = btn("识别本图", lambda: self._auto(False))
        self.batch = btn("批量识别", lambda: self._auto(True))
        self.accept = btn("采纳本图", self._accept)
        self.skip = btn("跳过", self._skip)
        self.undo = btn("撤销", self._undo)
        self.hidden = btn("不可见", lambda: self._place(None))
        self.previous = btn("", lambda: self._step(-1), "prev")
        self.next = btn("", lambda: self._step(1), "next")
        self.previous.setToolTip("上一幅")
        self.next.setToolTip("下一幅")
        self.guide = note("")
        self.commands = col(
            box(self.video_frame, self.capture),
            self.guide,
            self.info,
            box(self.order, self.hidden),
            box(self.undo, btn("重选", self._clear)),
            box(self.auto, self.batch),
            None,
            self.count,
            box(self.skip, self.accept),
            gap=8,
        )
        self.commands.setFixedWidth(228)
        return col(
            box(
                self.kind,
                self.view,
                self.previous,
                (self.frame, 1),
                self.next,
                btn("复位", self.preview.reset, kind="flat"),
            ),
            (box((self.preview, 1), self.commands, gap=15), 1),
        )

    def _import_page(self, paths):
        self.parameters = combo([])
        for path in dict.fromkeys(
            [*map(Path, paths), *sorted((self.project_dir / "calibration").glob("*.toml"))]
        ):
            self._add_file(path)
        self.parameters.setPlaceholderText("请选择标定文件")
        self.parameters.currentIndexChanged.connect(self._import_changed)
        self.resize_ok = check("已核对同一视场，没有旋转、镜像或裁切，允许等比换算")
        self.parameters.currentIndexChanged.connect(lambda *_: self.resize_ok.setChecked(False))
        self.resize_ok.toggled.connect(self._import_changed)
        self.lens_status = label("", "status", True)
        self.use_lens = btn("只用内参", lambda: self._import(True))
        self.use_all = btn("核对完整标定", lambda: self._import(False))
        self.new_lens = btn("重新计算内参", self._discard_lens, kind="flat")
        return col(
            box((self.parameters, 1), btn("打开文件…", self._choose)),
            self.resize_ok,
            box(self.use_lens, self.use_all, None),
            line(),
            self.lens_status,
            box(self.new_lens, None),
            None,
            margins=(6, 10, 6, 0),
            gap=14,
        )

    def _review_page(self):
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("请先核对已有参数，或采纳标定画面后计算。")
        self.confirmed = check("已核对机位、镜头、视场和尺度，平移单位为米，Z 轴向上")
        return col(
            (self.details, 1),
            self.confirmed,
            note("采用后用于项目分析。标定拟合误差不能代表实际动作测量精度。"),
        )

    def _work(self, fn, done, message="正在核对…"):
        if self.pending:
            return
        self.pending = done
        self.message.setText(message)
        self._controls()
        job = _Solve(fn)
        job.result.ready.connect(self._finished, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def _finished(self, result, error):
        done, self.pending = self.pending, None
        if self._closed:
            return
        self._controls()
        self.cancel.hide()
        self._message(error)
        if not error:
            try:
                done(result)
            except (ValueError, OSError, TypeError, RuntimeError, KeyError) as exc:
                self._message(str(exc))
        self._controls()

    def _message(self, text):
        if text and not any("一" <= c <= "龥" for c in text):
            self.message.setToolTip(text)
            text = "无法处理标定资料，请核对文件格式、画幅和点号。"
        else:
            self.message.setToolTip("")
        self.message.setText(text)

    def _controls(self, *args):
        ready = self.pending is None
        self.pages.setEnabled(ready)
        self.nav.setEnabled(ready)
        self.fit.setVisible(self.pages.currentIndex() == 0)
        self.fit.setEnabled(ready and bool(self.frames))
        self.apply_btn.setVisible(self.pages.currentIndex() == 2)
        self.apply_btn.setEnabled(ready and self.proposal is not None and self.confirmed.isChecked())
        self.confirmed.setEnabled(self.proposal is not None)
        self.new_lens.setVisible(self.lenses is not None)
        self.commands.setEnabled(self.current is not None and not self.preview.image.isNull())
        self.undo.setEnabled(bool(self.history))

    def _invalidate(self, *args):
        self.proposal = None
        self.projections = {}
        self.preview.projections = None
        self.confirmed.setChecked(False)
        self.details.clear()
        self._controls()

    def _import_changed(self, *args):
        self.lenses = self.lens_info = None
        self.lens_status.clear()
        self._invalidate()

    def _loaded(self, data):
        self.frames, self.sizes, self.stamps = data
        if not self.frames or self.settings.calibration_mode == "convert":
            self.buttons[1].click()
            self.message.setText("" if self.sizes else "请先准备各机位录像或标定画面。")
        if self.frames and not any(f.kind == "intrinsics" for f in self.frames):
            with QSignalBlocker(self.kind):
                self.kind.setCurrentIndex(1)
        self._views()

    def _views(self, *args):
        with QSignalBlocker(self.view):
            self.view.clear()
            for name in self.sizes:
                self.view.addItem(name, name)
        self._frames()

    def _frames(self, *args, select=None):
        kind = self.kind.currentData()
        with QSignalBlocker(self.frame):
            self.frame.clear()
            for i, f in enumerate(self.frames):
                if f.kind == kind and f.name == self.view.currentData():
                    self.frame.addItem(self._title(f), i)
                    if f is select:
                        self.frame.setCurrentIndex(self.frame.count() - 1)
        self._display()

    @staticmethod
    def _title(f):
        prefix = "已采纳" if f.approved else "已跳过" if f.omitted else "待核对" if f.points else ""
        return (prefix + "　" + f.title).strip()

    def _display(self, *args):
        ix = self.frame.currentData()
        self.current = None if ix is None else self.frames[ix]
        self.history.clear()
        self.preview.image = QImage()
        self.preview.update()
        self.previous.setEnabled(self.frame.currentIndex() > 0)
        self.next.setEnabled(self.frame.currentIndex() + 1 < self.frame.count())
        if self.current is None:
            self._controls()
            return
        f = self.current
        self.video_frame.setRange(1, f.count)
        self.video_frame.setValue(f.index + 1)
        self.video_frame.setVisible(f.count > 1)
        self.capture.setVisible(f.count > 1)
        self._work(f.image, self._display_image, "正在读取标定画面…")

    def _display_image(self, image):
        f = self.current
        if image.shape[1::-1] != self.sizes[f.name]:
            raise ValueError("本帧与标定资料尺寸不符")
        self.xyz = objects(self.settings, f.kind)
        scene = f.kind == "extrinsics" and self.settings.calibration_mode == "scene"
        self.auto.setVisible(not scene)
        self.batch.setVisible(f.kind == "intrinsics")
        self.order.setRange(1, len(self.xyz))
        self.guide.setText("按实测点编号逐路标注。" if scene else "按同一块板的左上内角起，逐行向右。")
        self.preview.projections = (
            self.projections.get(f.name) if f.kind == "extrinsics" and f.approved else None
        )
        self.preview.show_frame(image, f.points)
        self.preview.frame_board()
        self._refresh()
        if self.preview.projections is not None:
            self.message.setText("橙色为所选点，绿色为重投影点。调整点位后需重新计算。")

    def _point(self, *args):
        if not self.current or not hasattr(self, "xyz"):
            return
        ix = self.order.value() - 1
        self.preview.active = ix
        self.preview.update()
        loc = self.current.points.get(ix, "待选")
        desc = "不可见" if loc is None else "已选" if isinstance(loc, tuple) else loc
        if self.preview.projections is not None and isinstance(loc, tuple):
            delta = np.linalg.norm(self.preview.projections[ix] - np.asarray(loc))
            desc += f"　偏差 {delta:.2f} 像素"
        if self.current.kind == "extrinsics" and self.settings.calibration_mode == "scene":
            hint = "，".join(f"{n:g}" for n in self.xyz[ix]) + " 米"
        else:
            n = target(self.settings, self.current.kind).cols
            hint = f"第 {ix // n + 1} 行，第 {ix % n + 1} 列"
        self.info.setText(f"{hint}　{desc}")

    def _refresh(self):
        f = self.current
        self.frame.setItemText(self.frame.currentIndex(), self._title(f))
        self.order.setValue(next((i + 1 for i in range(len(self.xyz)) if i not in f.points), 1))
        self._point()
        self.preview.points = f.points
        self.preview.update()
        n = sum(v is not None for v in f.points.values())
        accepted = sum(1 for t in self.frames if t.kind == f.kind and t.name == f.name and t.approved)
        self.count.setText(f"可见 {n} / {len(self.xyz)} 点　已采纳 {accepted} 幅")
        self._controls()

    def _step(self, delta):
        self.frame.setCurrentIndex(min(self.frame.count() - 1, max(0, self.frame.currentIndex() + delta)))

    def _capture(self):
        f = self.current
        index = self.video_frame.value() - 1
        row = next((q for q in self.frames if q.path == f.path and q.index == index), None)
        if row is None:
            row = Frame(f.kind, f.name, f.path, index, f.count)
            self.frames.append(row)
        self._frames(select=row)

    def _save(self):
        self._dirty = True
        self.history.append((self.current.points.copy(), self.current.approved, self.current.omitted))
        self.current.approved = self.current.omitted = False
        self._invalidate()

    def _place(self, point):
        self._save()
        self.current.points[self.order.value() - 1] = point
        self._refresh()

    def _clear(self):
        self._save()
        self.current.points.clear()
        self._refresh()

    def _undo(self):
        if self.history:
            self._invalidate()
            f = self.current
            f.points, f.approved, f.omitted = self.history.pop()
            self._refresh()

    def _skip(self):
        self._save()
        self.current.omitted = True
        self._refresh()
        self._step(1)

    def _accept(self):
        f = self.current
        if len(f.points) != len(self.xyz):
            self.message.setText("请逐个确认点位，遮挡时选「不可见」。")
            return
        try:
            f.observe(self.xyz, self.sizes[f.name])
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        if f.kind == "extrinsics":
            for other in self.frames:
                if other.kind == f.kind and f.name == other.name:
                    other.approved = False
        self._dirty = True
        self._invalidate()
        f.approved, f.omitted = True, False
        self._refresh()
        if self.next.isEnabled():
            self._step(1)
        elif self.view.currentIndex() + 1 < self.view.count():
            self.view.setCurrentIndex(self.view.currentIndex() + 1)
        else:
            self.message.setText("已采纳当前画面。")

    def _auto(self, batch):
        work = (
            [f for f in self.frames if f.kind == "intrinsics" and not f.points and not f.omitted]
            if batch
            else [self.current]
        )
        self.stop.clear()
        self.cancel.setVisible(batch)
        settings = self.settings

        def detect():
            results = []
            for f in work:
                if self.stop.is_set():
                    break
                try:
                    results.append((f, auto_points(f.image(), settings, f.kind), ""))
                except (ValueError, OSError, cv2.error) as exc:
                    results.append((f, None, str(exc)))
            return results

        def ready(results):
            if not batch and results and results[0][1]:
                self._save()
            for f, points, _ in results:
                if points:
                    self._dirty = True
                    f.points = points
            self._refresh()
            if any(f is self.current and points for f, points, _ in results):
                self.preview.frame_board()
            n = sum(bool(row[1]) for row in results)
            if batch:
                self.message.setText(
                    f"已识别 {n} / {len(results)} 幅。逐幅核对编号后采纳，或跳过不清晰画面。"
                )
            elif results:
                self._message(results[0][2] or "请核对点号和方向。")

        self._work(detect, ready, "正在识别角点，可停止并保留已识别的画面。")

    def _solve(self):
        self._invalidate()

        def ready(data):
            proposal, self.projections = data
            self._review(proposal)
            if self.current and self.current.kind == "extrinsics" and self.current.approved:
                self.preview.projections = self.projections[self.current.name]
                self.preview.update()

        self._work(
            lambda: solve(self.settings, self.frames, self.sizes, self.lenses, self.lens_info),
            ready,
            "正在拟合内外参…",
        )

    def _add_file(self, path):
        title = path.name
        if path.parent == self.project_dir / "calibration":
            title = "项目　" + title
        elif path.name == "session.json" or path.parent.name == "recording_calibration":
            title = "录制时的标定　" + title
        self.parameters.addItem(title, path)
        self.parameters.setItemData(self.parameters.count() - 1, str(path), Qt.ToolTipRole)
        self.parameters.setCurrentIndex(self.parameters.count() - 1)

    def _choose(self):
        d = QFileDialog(self, "选择相机参数")
        d.setOption(QFileDialog.DontUseNativeDialog)
        d.setNameFilter("相机参数 (*.toml *.json)")
        d.setFileMode(QFileDialog.ExistingFile)
        d.fileSelected.connect(lambda path: self._add_file(Path(path)))
        present_inline(self, d)

    def _discard_lens(self):
        self.lenses = self.lens_info = None
        self.lens_status.clear()
        self._invalidate()
        self.buttons[0].click()
        self.kind.setCurrentIndex(0)

    def _import(self, only_lens):
        self._invalidate()
        path = self.parameters.currentData()
        if path is None:
            self.message.setText("请选择参数文件。")
            return
        resize = self.resize_ok.isChecked()

        def read():
            stamp = _stamp(path)
            from .capture_geometry import capture_geometry
            data = import_parameters(path, self.sizes, intrinsics_only=only_lens, resize=resize,
                                     geometry=capture_geometry(self.project_dir))
            return stamp, data

        def ready(result):
            stamp, data = result
            self.stamps[path] = stamp
            if only_lens:
                self.lenses, self.lens_info = data
                self.lens_status.setText("当前内参　" + path.name)
                self.buttons[0].click()
                self.kind.setCurrentIndex(1)
            else:
                self._review(data)

        self._work(read, ready)

    def _review(self, data):
        from .realtime_calibration_checks import coverage_hint, lens_summary

        self.proposal = data
        cameras, meta = data
        quality = meta["quality"]
        lines = []
        if "file" in quality:
            lines.append("参数文件　" + quality["file"])
            if not quality.get("source_profiles"):
                lines.append("文件未记录拍摄设备，请逐路核对镜头、视场、对焦和相机位置。")
            if quality["resized"]:
                lines.append("依据完整视场等比换算内参。请逐路核实画幅。")
        elif meta["source"] == "project-board":
            lines.append(
                "原点为印刷板左上外角，X 轴向右。"
                + (
                    "Z 轴沿板面向上。"
                    if self.settings.extrinsics_board_position == "vertical"
                    else "Y 轴沿板面向上，Z 轴朝向印刷面外。"
                )
            )
        else:
            lines.append("使用实测场景点坐标。")
        for name, c in cameras.items():
            text = f"{name}　{c.size[0]} × {c.size[1]}"
            if (v := quality.get("intrinsics", {}).get(name, {})) and "rms_px" in v:
                text += f"　内参 {v['views']} 幅，均方根误差 {v['rms_px']:.2f} 像素"
                if summary := lens_summary(v):
                    text += "　" + summary
            if v := quality.get("fit", {}).get(name):
                text += f"　外参 {v['count']} 点，重投影误差第 95 百分位 {v['p95_px']:.2f} 像素"
            if hint := coverage_hint(quality.get("scene_coverage", {}).get(name)):
                text += "　" + hint
            lines.append(text)
        if self.projections:
            lines.append("返回「采集与选点」的外参画面核对绿色重投影点。")
        self.details.setPlainText("\n\n".join(lines))
        self.details.setAccessibleName("标定复核详情")
        self.buttons[2].click()
        self._controls()

    def _apply(self):
        if self._closed or self.pending or not self.proposal or not self.confirmed.isChecked():
            return
        try:
            if any(stamp != _stamp(path) for path, stamp in self.stamps.items()):
                raise ValueError("资料发生变化，请返回后重新核对")
            if self.on_apply(*self.proposal) is False:
                return
        except (ValueError, RuntimeError, OSError) as exc:
            self.message.setText(str(exc))
            self.confirmed.setChecked(False)
            return
        self._dirty = False
        self.close()

    def showEvent(self, event):
        super().showEvent(event)
        host = self.window()
        if host is not self and self._host is None:
            self._host = host
            host.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is self._host and event.type() == QEvent.Close and not self.close():
            event.ignore()
            return True
        return False

    def closeEvent(self, event):
        if (
            self._dirty
            and not self._closed
            and not confirm(
                self, "离开标定", "尚未采用本次选点。离开后将放弃这些点位，已有标定保持不变。", "放弃选点"
            )
        ):
            event.ignore()
            return
        if not self._closed:
            self._closed = True
            if self._host:
                self._host.removeEventFilter(self)
            self.stop.set()
            self.closed.emit()
        super().closeEvent(event)

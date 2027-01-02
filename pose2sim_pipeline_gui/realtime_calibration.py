"""Non-modal spatial calibration for a live session, with explicit activation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import numpy as np
from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QPlainTextEdit,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .inline_panel import present_inline
from .realtime_board import BoardSeries
from .realtime_board_panel import BoardPanel
from .realtime_calibration_checks import coverage_hint, lens_summary
from .lab_ui import (
    box,
    btn,
    check,
    col,
    combo,
    edit,
    label,
    line,
    note,
    scroll,
)
from .realtime_calibration_core import (
    camera_issues,
    candidate,
    check_reference,
    difference,
    match_parameters,
    profiles,
    read_parameters,
    restore_cameras,
    usable_cameras,
)
from .realtime_calibration_fit import (
    fit_board_scene,
    fit_motion,
    fit_scene,
    held_out,
    motion_sample,
    reference_layout,
)
from .realtime_calibration_preview import CameraPreview, camera_name, readiness

__all__ = ["CalibrationDialog", "camera_issues", "restore_cameras", "usable_cameras"]


class _Result(QObject):
    ready = Signal(object, str)


class _Solve(QRunnable):
    def __init__(self, work):
        super().__init__()
        self.work = work
        self.result = _Result()

    def run(self):
        try:
            data = self.work()
        except Exception as exc:  # noqa: BLE001 - forward worker failures across the Qt thread boundary
            self.result.ready.emit(None, str(exc) or type(exc).__name__)
        else:
            self.result.ready.emit(data, "")


class _ReferenceImage(QWidget):
    """Preserve letterboxing when collecting independent endpoints."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.image = QImage()
        self.points = []
        self.limit = 2
        self.empty_hint = "截取各路画面后，依次点选两个端点"
        self.zoom, self.pan = 1.0, QPointF()
        self.setToolTip("滚轮以指针为中心缩放，右击复位")
        self.setCursor(Qt.CrossCursor)

    def show_frame(self, image, points):
        frame = np.ascontiguousarray(image)
        h, w = frame.shape[:2]
        self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy()
        self.points = points
        self.zoom, self.pan = 1.0, QPointF()
        self.update()

    def area(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        w, h = size.width() * self.zoom, size.height() * self.zoom
        return QRectF((self.width() - w) / 2 + self.pan.x(), (self.height() - h) / 2 + self.pan.y(), w, h)

    def wheelEvent(self, event):
        if self.image.isNull() or not self.area().contains(event.position()):
            event.ignore()
            return
        scale = max(1.0, min(16.0, self.zoom * (1.5 if event.angleDelta().y() > 0 else 1 / 1.5)))
        pointer = event.position() - QPointF(self.width() / 2, self.height() / 2)
        self.pan = pointer + (self.pan - pointer) * (scale / self.zoom) if scale > 1.0 else QPointF()
        self.zoom = scale
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#f2f2ef"))
            if self.image.isNull():
                p.drawText(self.rect(), Qt.AlignCenter, self.empty_hint)
                return
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            area = self.area()
            p.drawImage(area, self.image)
            p.setPen(QPen(QColor("#d56a25"), 2))
            for i, point in enumerate(self.points):
                if point is None:
                    continue
                x, y = point
                x = round(area.x() + (x + 0.5) * area.width() / self.image.width())
                y = round(area.y() + (y + 0.5) * area.height() / self.image.height())
                p.drawEllipse(x - 6, y - 6, 12, 12)
                p.drawText(x + 9, y - 6, "AB"[i] if self.limit == 2 else str(i + 1))

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.zoom, self.pan = 1.0, QPointF()
            self.update()
            return
        if self.image.isNull() or event.button() != Qt.LeftButton or len(self.points) >= self.limit:
            return
        area, point = self.area(), event.position()
        if area.contains(point):
            self.points.append(
                (
                    (point.x() - area.x()) * self.image.width() / area.width() - 0.5,
                    (point.y() - area.y()) * self.image.height() / area.height() - 0.5,
                )
            )
            self.update()
            self.changed.emit()


class _Landmarks(QWidget):
    """One frozen set, held in memory only. Fitting and checks have separate sets."""

    def __init__(self, on_capture):
        super().__init__()
        self.frames, self.pixels = {}, {}
        self.view = combo([])
        self.view.currentIndexChanged.connect(self._show)
        self.preview = _ReferenceImage()
        self.live = CameraPreview()
        self.preview.hide()
        self.preview.changed.connect(self._count)
        self.capture = btn("重新截取", on_capture)
        self.count = label("待截取", "muted")
        self.hidden_point = btn("不可见", self._skip)
        self.hidden_point.hide()
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        self.tools = box(
            self.capture,
            self.view,
            self.count,
            self.hidden_point,
            btn("退一点", self._back),
            btn("重选本路", self._restart),
        )
        self.tools.hide()
        body.addWidget(self.tools)
        body.addWidget(self.live, 1)
        body.addWidget(self.preview, 1)

    def clear(self):
        self.tools.hide()
        self.preview.hide()
        self.live.show()
        self.view.clear()
        self.frames.clear()
        self.pixels.clear()
        self.preview.image = QImage()
        self.preview.points = []
        self.preview.update()
        self.count.setText("待截取")

    def freeze(self, snap, cameras, limit):
        self.clear()
        self.live.hide()
        self.tools.show()
        self.preview.show()
        self.frames = {k: snap[k]["image"].copy() for k in cameras}
        self.pixels = {k: [] for k in cameras}
        self.preview.limit = limit
        self.hidden_point.setVisible(limit > 2)
        for name in self.frames:
            self.view.addItem(name, name)

    def _skip(self):
        if self.pixels and 2 < self.preview.limit and len(self.preview.points) < self.preview.limit:
            self.preview.points.append(None)
            self._count()

    def _show(self):
        key = self.view.currentText()
        if key in self.frames:
            self.preview.show_frame(self.frames[key], self.pixels[key])
            self._count()

    def _restart(self):
        if self.pixels:
            self.pixels[self.view.currentText()].clear()
            self._show()

    def _back(self):
        if self.pixels and self.preview.points:
            self.preview.points.pop()
            self.preview.update()
            self._count()

    def _count(self):
        done = sum(len(v) == self.preview.limit for v in self.pixels.values())
        n = len(self.preview.points)
        self.hidden_point.setEnabled(n < self.preview.limit)
        step = f"请选第 {n + 1} 点　" if n < self.preview.limit and self.preview.limit > 2 else ""
        self.count.setText(f"{step}已选 {done} / {len(self.pixels)} 路")


def _summary(meta):
    if not meta:
        return "尚未选择"
    scale = "米制" if meta["scale"] else "相对尺度"
    vertical = "有竖直依据" if meta["vertical"] else "竖直待核对"
    return f"{meta['source']}　{len(meta['cameras'])} 路 · {scale} · {vertical}"


def _describe(meta):
    lines = [_summary(meta)]
    quality = meta["quality"]
    if quality.get("resolved_placements"):
        lines.append("结合其余板位核对朝向　板位 " + "、".join(map(str, quality["resolved_placements"])))
    lenses = quality.get("intrinsics")
    if isinstance(lenses, dict):
        for name, check in lenses.items():
            if isinstance(check, dict) and (summary := lens_summary(check)):
                lines.append(f"{camera_name(name)}　内参{summary}")
    if "scene_mm" in quality:
        lines.append(f"场景点 {len(quality['scene_mm'])} 个　拟合重投影误差")
    if "placements" in quality and "board_fit" not in quality:
        lines.append(f"静止板位 {quality['placements']} 组　拟合重投影误差")
        if "origin" in quality:
            lines.append(f"原点 · 板位 {quality['origin']} 左上角")
    if "held_out" in quality:
        lines.append(
            f"求解 {quality['fitted_groups']} 组　留出 {quality['held_out_groups']} 组　留出重投影误差"
        )
    for k, r in (quality.get("fit") or quality.get("held_out") or {}).items():
        lines.append(
            f"{camera_name(k)}　中位数 {r['median_px']:.2f} 像素　第 95 百分位 {r['p95_px']:.2f} 像素"
        )
        if hint := coverage_hint(quality.get("scene_coverage", {}).get(k)):
            lines.append(hint)
    if "board_fit" in quality:
        lines.append(f"共同板位 {quality['placements']} 组　拟合重投影误差")
        for k, r in quality["board_fit"].items():
            lines.append(f"{camera_name(k)}　中位数 {r['median_px']:.2f} 像素　第 95 百分位 {r['p95_px']:.2f} 像素")
    if "active_comparison" in quality:
        lines.append("同一留出动作 · 当前标定")
        for k, r in quality["active_comparison"].items():
            lines.append(
                f"{camera_name(k)}　中位数 {r['median_px']:.2f} 像素　第 95 百分位 {r['p95_px']:.2f} 像素"
            )
    if "checks" in quality:
        checks = quality["checks"]
        median, p95 = np.percentile([abs(c["error_mm"]) for c in checks], (50, 95))
        lines.append(
            f"另测 {len(checks)} 段　长度绝对误差中位数 {median:.1f} 毫米　第 95 百分位 {p95:.1f} 毫米"
        )
        latest = checks[-1]
        lines.append(f"最近一段　重建 {latest['measured_mm']:.1f} mm　差值 {latest['error_mm']:+.1f} mm")
        if "delta_mm" in latest:
            for tag, delta in zip("AB", latest["delta_mm"]):
                lines.append(f"{tag} 点 X / Y / Z 差值　" + " / ".join(f"{v:+.1f}" for v in delta) + " mm")
        if "active_error_mm" in latest:
            lines.append(f"同一段 · 当前标定长度差值 {latest['active_error_mm']:+.1f} mm")
        if "other_error_mm" in latest:
            lines.append(f"同一段 · {latest['other_source']}长度差值 {latest['other_error_mm']:+.1f} mm")
    return "\n".join(lines)


def _review(meta, observed):
    lines = []
    for name, current in observed.items():
        before = meta.get("profiles", {}).get(name)
        if not before:
            reason = "无设备记录，需核对机位对应、镜头、方向和尺寸"
        else:
            reason = difference(before, current, allow_reconnect=True)
            if not reason:
                if before != current:
                    reason = "相机会话或锁定已更新，请核对机位、对焦与四周视场"
                else:
                    reason = "已知设置一致，请确认相机未移动"
        lines.append(f"{camera_name(name)}　{reason}")
    return "\n".join(lines)


class CalibrationDialog(BoardPanel, QDialog):
    """Nothing is written to a project. Export creates a new file on request."""

    monoRequested = Signal()
    timingRequested = Signal()

    def __init__(self, parent, project_dir: Path | None, snapshot, apply):
        super().__init__(parent)
        self.setWindowTitle("MotionLab · 空间标定")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        bounds = self.screen().availableGeometry()
        self.resize(min(840, bounds.width() - 48), min(730, bounds.height() - 54))
        self.snapshot, self.on_apply = snapshot, apply
        self.motion_snapshot = snapshot
        self.project_dir = project_dir
        self.current = ({}, {})
        self.proposal = None
        self.undo_stack = []
        self.intrinsics = {}
        self.observed = {}
        self.lens_quality = {}
        self.alternatives = []
        self.frames = []
        self.pending = None
        self.clock = QTimer(self)
        self.clock.setInterval(70)
        self.clock.timeout.connect(self._observe)
        self.context = dict
        self.has_context = False
        self.loaded = None
        self.waiting_for_lens = None
        self.page = "home"
        self.page_timer = QTimer(self)
        self.page_timer.setInterval(150)
        self.page_timer.timeout.connect(self._refresh_preview)
        self.message = label("", "status", True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.heading = label("空间标定", "heading")
        self.back = btn("返回", self.close, "prev", kind="flat")
        self.change = btn("更换方法", lambda: self.show_method("home"), kind="flat")
        self.review = btn("查看标定", lambda: self.show_method("review"), kind="flat")
        self.more = btn("操作说明", self._help, kind="flat")
        self.more.setCheckable(True)
        self.explanation = note("")
        self.explanation.hide()
        self.active = note("")
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFixedHeight(110)
        self.details.setAccessibleName("标定依据与误差")
        self.confirmed = check("已核对本次设备、机位、镜头、视场和坐标方向")
        self.apply_btn = btn("应用标定", self._apply, primary=True)
        self.undo_btn = btn("撤销应用", self._undo)
        self.clear_btn = btn("停用标定", self._clear)
        self.export_btn = btn("另存候选", self._export)
        self.check_btn = btn("独立核对", lambda: self.show_method("check"))
        self.pages = QStackedWidget()
        self.pages.setMinimumHeight(88)
        self.pages.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.routes = {}
        for key, widget in (
            ("home", self._home_page()),
            ("reuse", self._reuse_page()),
            ("board", self._board_page()),
            ("scene", self._scene_page()),
            ("body", self._body_page()),
            ("check", self._check_page()),
            ("review", self._review_page()),
            ("lens", self._lens_page()),
        ):
            self.routes[key] = self.pages.addWidget(scroll(widget))
        self.tab_buttons = [*self.choices.values(), self.check_btn]
        self.next_btn = btn("继续", self._continue, primary=True)
        self.extra = btn("", self._secondary)
        self.actions = box((self.message, 1), self.extra, self.next_btn, self.apply_btn, gap=8)
        body = QVBoxLayout(self)
        body.setContentsMargins(5, 4, 5, 4)
        body.setSpacing(9)
        body.addWidget(
            box(
                self.back,
                label(" / ", "muted"),
                self.heading,
                None,
                self.more,
                self.change,
                self.review,
                gap=6,
            )
        )
        body.addWidget(self.explanation)
        body.addWidget(self.pages, 1)
        body.addWidget(line())
        body.addWidget(self.actions)
        self.confirmed.toggled.connect(self._controls)
        self.accept_lens.toggled.connect(self._controls)
        self.kind.currentIndexChanged.connect(self._board_options)
        self._board_options()
        for button in self.findChildren(type(self.apply_btn)):
            button.setAutoDefault(False)
        self.show_method("home")

    def _home_page(self):
        self.home_preview = CameraPreview()
        self.condition = label("", "status", True)
        self.time_btn = btn("电脑机位时间偏移", lambda: self._request(self.timingRequested), kind="flat")
        self.choices = {}
        self.selected = "board"
        for name, title in (
            ("reuse", "已有参数"),
            ("board", "标定板"),
            ("scene", "实测场景点"),
            ("body", "人体辅助"),
        ):
            choice = btn(title, lambda key=name: self._select(key), kind="entry")
            choice.setCheckable(True)
            choice.setAutoExclusive(True)
            choice.setStyleSheet(
                "QPushButton#entry{padding:7px 14px} QPushButton#entry:checked{background:#262623;color:white;border-radius:7px}"
            )
            choice.setMinimumWidth(140)
            self.choices[name] = choice
        self.options = col(*self.choices.values(), None, gap=6)
        self.step_hint = label("", "status", True)
        self.home_guide = box(self.options, (self.home_preview, 1), gap=20)
        return col(
            box((self.condition, 1), self.time_btn), (self.home_guide, 1), self.active, self.step_hint, gap=9
        )

    def _select(self, key):
        self.selected = key
        self.choices[key].setChecked(True)
        self.step_hint.setText(
            {
                "reuse": "机位没动可沿用整套标定。重新架设后，只复用镜头内参。",
                "board": "各路同时看清同一块静止板。"
                if self.intrinsics
                else "首次标定先用棋盘格或 ChArUco 采集各镜头内参。",
                "scene": "用实测点、L 形参照或立体框架定坐标。有共同板位可联合求解。",
                "body": "一人在共同视野活动。需要可比较的拍摄时间和已知镜头内参。",
            }[key]
        )

    def _reuse_page(self):
        self.available = combo([])
        self.available.setPlaceholderText("暂无项目参数")
        if self.project_dir:
            for path in sorted((self.project_dir / "calibration").glob("*.toml")):
                self.available.addItem(path.name, path)
            for path in sorted((self.project_dir / "source/realtime").glob("*/session.json")):
                self.available.addItem("实时记录 · " + path.parent.name, path)
            for path in sorted((self.project_dir / "source/realtime").glob("*/calibration_*.json")):
                self.available.addItem("实时标定 · " + path.stem.partition("_")[-1], path)
        self.reuse_current = btn("核对现用参数", self._reuse)
        self.open_file = btn("打开文件…", self._select_file)
        self.load_project = btn("载入参数", lambda: self._read(self.available.currentData()))
        self.import_info = QPlainTextEdit()
        self.import_info.setReadOnly(True)
        self.import_info.setAccessibleName("文件参数与当前机位比对")
        self.import_info.setMinimumHeight(98)
        self.mapping = edit(hint="例如 cam01=cam_0, cam02=cam_1")
        self.accept_lens = check("已核对镜头、对焦、变焦、分辨率与畸变设置")
        self.resized = check("已用四周参照物确认同一视场和方向，无裁切，允许等比换算")
        self.metres = check("平移单位为米")
        self.ground = check("Z 轴向上，地面为零")
        self.mapping_toggle = btn("机位对应与尺寸", None, kind="flat")
        self.mapping_toggle.setCheckable(True)
        self.advanced = col(self.mapping, self.resized)
        self.mapping_toggle.toggled.connect(self.advanced.setVisible)
        self.advanced.hide()
        self.available.currentIndexChanged.connect(self._different_source)
        self.import_options = col(
            (self.import_info, 1),
            box(self.mapping_toggle, None),
            self.advanced,
            self.accept_lens,
            box(self.metres, self.ground, None),
            gap=8,
        )
        self.import_preview = CameraPreview()
        return col(
            box(self.available, self.load_project, self.open_file, self.reuse_current),
            (self.import_preview, 1),
            (self.import_options, 1),
        )

    def _different_source(self, *_):
        self.loaded = None
        self.accept_lens.setChecked(False)
        self._controls()

    def _scene_page(self):
        self.scene = _Landmarks(self._freeze_scene)
        self.scene.preview.empty_hint = "截取后按坐标行号点选，每路至少六点可见"
        self.scene_xyz = QPlainTextEdit()
        self.scene_xyz.setFixedHeight(80)
        self.scene_xyz.setPlaceholderText("至少 6 个实测点，每行填写 X Y Z，单位为米")
        self.scene_xyz.textChanged.connect(self.scene.clear)
        self.scene_xyz.textChanged.connect(self._controls)
        self.scene_ground = check("Z 轴向上，地面为零")
        self.joint = check("联合共同板位")
        self.joint.toggled.connect(self._controls)
        self.scene_layout = combo([("自填坐标", "custom"), ("L 形 · 6 点", "arms"), ("立体框架 · 8 点", "frame")])
        self.spans = [edit(hint=f"{axis} 长度 m") for axis in "XYZ"]
        for control in self.spans:
            control.setMaximumWidth(100)
        self.fill_points = btn("生成坐标", self._fill_points)
        self.layout_hint = note("")
        self.scene_layout.currentIndexChanged.connect(self._layout_fields)
        self._layout_fields()
        return col(
            box(self.scene_layout, *self.spans, self.fill_points, None),
            self.layout_hint, box((self.scene_xyz, 1), col(self.scene_ground, self.joint)),
            (self.scene, 1), gap=6
        )

    def _layout_fields(self):
        kind = self.scene_layout.currentData()
        for i, control in enumerate(self.spans):
            control.setVisible(kind == "frame" or (kind == "arms" and i < 2))
        self.fill_points.setVisible(kind != "custom")
        self.layout_hint.setVisible(kind != "custom")
        self.layout_hint.setText(
            "X 臂三等分、Y 臂二等分。先原点，再沿 X、Y 依次标记。"
            if kind == "arms" else "从原点沿 X 再沿 Y 绕底面一周，顶面按相同顺序标记。"
        )

    def _fill_points(self):
        frame = self.scene_layout.currentData() == "frame"
        try:
            coords = reference_layout([float(c.text()) for c in self.spans[:3 if frame else 2]], frame=frame)
        except ValueError:
            return self._fail("请填写各轴实测长度，单位为米。")
        if self.scene_xyz.toPlainText().strip():
            return self._fail("请先清空原坐标，重新生成后需逐路选点。")
        self.scene_xyz.setPlainText("\n".join(" ".join(f"{v:.10g}" for v in row) for row in coords))
        self.message.setText("请对照实物核对点位和坐标。")

    def _body_page(self):
        self.baseline = edit(hint="留空时只提供相对尺度")
        self.body_preview = CameraPreview()
        self.sample_info = label("请一人前后走动、侧移并伸展手臂，保持全身入画。", "status", True)
        self.body_status = note("")
        return col(
            self.body_status,
            box(label("前两台镜头中心间距（米）"), self.baseline),
            (self.body_preview, 1),
            self.sample_info,
        )

    def _check_page(self):
        self.reference = _Landmarks(self._freeze)
        self.length = edit(hint="另行实测的长度（毫米）")
        self.world = edit(hint="选填 A、B 的六个坐标（毫米）")
        return col(
            note("另放未参与拟合的标尺，逐路按相同顺序点选 A、B 两端。"),
            (self.reference, 1),
            box((self.length, 1), (self.world, 2)),
        )

    def _review_page(self):
        self.limit = note("")
        self.compare = combo([])
        self.compare.setAccessibleName("切换标定候选")
        self.compare.currentIndexChanged.connect(self._switch_proposal)
        self.compare.hide()
        self.review_preview = CameraPreview()
        return col(
            self.compare,
            (self.review_preview, 2),
            (self.details, 1),
            self.limit,
            box(self.check_btn, self.export_btn, None, self.undo_btn, self.clear_btn),
            self.confirmed,
            gap=12,
        )

    def _lens_page(self):
        return col(
            None,
            label("先取得镜头内参", "heading"),
            note("镜头内参描述成像方式。可以从文件载入，也可用棋盘格或 ChArUco 采集。"),
            None,
        )

    def set_context(self, provider):
        self.context = provider
        self.has_context = True
        self._refresh_preview()

    def _request(self, signal):
        if self.pending or self.clock.isActive() or self.context().get("busy"):
            return
        self.reject()
        signal.emit()

    def _help(self, *_):
        self.explanation.setText(
            {
                "home": "多机重建要核对拍摄时间、共同视场和标定。手机若需录像，先准备到就绪状态，再核对镜头与机位。",
                "reuse": "可打开 Pose2Sim、Caliscope 的 TOML 或实时标定 JSON。手机准备录像或重连后，核对镜头锁定和画面四周。相机移动后需重新求外参。",
                "board": {
                    "chess": "8 列 5 行方格对应 4 行 7 列内角点。外参要求内角点一奇一偶，左上格为黑色。",
                    "charuco": "填写内角点行列和编码位数。标记边长为方格的 75%，字典大小为 250。",
                }.get(
                    self.kind.currentData(),
                    "各路只留同一编号的一个完整标记，测量含黑边的外沿。单个标记只能求外参。",
                )
                + "自动采集时逐处停稳。进入「共同板位」后另采外参，原点板位的 X 轴向右，Y 轴向上。未实测边长时仅有相对尺度。",
                "scene": "实测点应覆盖不同高度和深度。遮挡时选「不可见」。联合求解前请用实测边长采集共同板位。坐标以场景为准。",
                "body": "每组时差加两路校时不确定度须在 20 毫秒内。末四分之一动作留作检查。人体辅助不能确定地面与竖直方向。",
                "check": "滚轮放大，右击复位。长度差值为重建减去实测，另测位置须与标定使用同一坐标系。",
                "review": "较小的重投影误差仍可能伴随尺度或深度偏差。请另用独立标尺检查。另存文件可在下次打开。",
                "lens": "镜头、对焦、变焦和画幅需与本次拍摄一致。",
            }[self.page]
        )
        self.explanation.setVisible(self.more.isChecked())

    def show_method(self, method):
        if self.pending:
            return
        if method != "review":
            self.confirmed.setChecked(False)
        self._pause_auto()
        if self.clock.isActive():
            self._toggle_samples()
        if method in ("scene", "body") and not self.intrinsics:
            self.waiting_for_lens = method
            method = "lens"
        if method == "home":
            self.waiting_for_lens = None
            self._select(self.selected)
        if method == "review":
            self._update_review()
        self.page = method
        self.message.clear()
        self.more.setChecked(False)
        self.explanation.hide()
        self.heading.setText(
            {
                "home": "空间标定",
                "reuse": "复用参数",
                "board": "标定板",
                "scene": "实测场景点",
                "body": "人体辅助",
                "check": "独立核对",
                "review": "复核标定",
                "lens": "镜头内参",
            }[method]
        )
        self.pages.setCurrentIndex(self.routes[method])
        self._refresh_preview()
        self._controls()

    def _update_review(self):
        if not self.proposal and self.current[0]:
            self.proposal = self.current
        if self.proposal:
            _, meta = self.proposal
            is_active = meta["version"] == self.current[1].get("version")
            title = "现用标定" if is_active else "候选标定"
            text = title + "　" + _describe(meta)
            if self.current[1] and not is_active:
                text += "\n\n现用标定　" + _summary(self.current[1])
            self.details.setPlainText(text)
            self.details.setToolTip("标定版本　" + meta["version"])
            note_text = (
                "应用仅影响本次实时监控和后续运动记录。"
                if not is_active
                else "已应用，重建仍需通过逐帧时间和可见性检查。"
            )
            if not meta["scale"]:
                note_text += "相对尺度不能用于实际距离或线速度。"
            if not meta["vertical"]:
                note_text += "尚无竖直方向依据。"
            self.limit.setText(note_text)
        else:
            self.details.setPlainText("未选定候选标定。")
            self.limit.clear()

    def showEvent(self, event):
        super().showEvent(event)
        self.page_timer.start()
        self._refresh_preview()
        self._controls()

    def hideEvent(self, event):
        self.page_timer.stop()
        self._pause_auto()
        super().hideEvent(event)

    def _refresh_preview(self):
        if self.page == "lens":
            return
        if (self.page == "scene" and self.scene.frames) or (self.page == "check" and self.reference.frames):
            return
        try:
            views = self.motion_snapshot() if self.page == "body" else self.snapshot()
            state = self.context()
        except (KeyError, RuntimeError, OSError, ValueError, TypeError):
            views, state = {}, {}
        names = state.get("names", list(views))
        if self.page == "home":
            self.home_preview.show_views(names, views)
            count = len(names)
            single = count < 2
            self.options.setVisible(not single)
            status = readiness(names, views)
            if not single and state.get("mode") == "mono":
                status = "单机估计无需标定。" + status
            self.condition.setText(status)
            local = state.get("local", any(v.get("mode") == "local" for v in views.values()))
            self.time_btn.setVisible(not single and self.has_context and bool(local))
            self.time_btn.setEnabled(not state.get("busy"))
            self.step_hint.setVisible(not single)
            self.active.setVisible(bool(self.current[0]))
            if self.current[0]:
                issues = camera_issues(*self.current, views)
                if issues:
                    name = next(iter(issues))
                    self.active.setText(f"现用标定待复核　{camera_name(name)}　{issues[name]}")
                else:
                    self.active.setText("现用标定　" + _summary(self.current[1]))
            if single:
                self.next_btn.setText("使用单机估计")
                self.next_btn.setEnabled(count == 1 and not state.get("busy") and self.has_context)
            else:
                self.next_btn.setEnabled(True)
                self.next_btn.setText("继续")
        elif self.page == "board":
            series = self._series
            index = self.board_index.currentIndex()
            selected = series.records[index] if 0 <= index < len(series.records) else None
            self.board_preview.show_views(names, views, series.by_camera(), selected)
        elif self.page == "reuse":
            self.import_preview.show_views(names, views)
        elif self.page in ("scene", "check"):
            marks = self.scene if self.page == "scene" else self.reference
            marks.live.show_views(names, views)
        elif self.page == "review":
            self.review_preview.setVisible(self.pages.height() >= 350)
            if not self.review_preview.isHidden():
                self.review_preview.show_views(names, views)
        else:
            self.body_preview.show_views(names, views)
            available = False
            if not state.get("bones", True) and not any(v.get("points2d") for v in views.values()):
                text = "请先在实时监控中开启骨架。"
            elif any(k not in views or views[k].get("stale") for k in self.intrinsics):
                text = "请等待各路画面更新。"
            elif any(
                not v.get("trusted_time")
                or v.get("uncertainty_s", 0.0) is None
                or not np.isfinite(v.get("uncertainty_s", 0.0))
                for v in views.values()
            ):
                text = "各机位需要可靠拍摄时间。只有收帧时间时，请改用静止标定板。"
            else:
                available = True
                text = (
                    "前两台镜头为"
                    + "、".join(camera_name(k) for k in list(self.intrinsics)[:2])
                    + "。末四分之一动作用来核对。"
                )
            self.body_status.setText(text)
            self.body_ready = available
            self.next_btn.setEnabled(available or self.clock.isActive() or len(self.frames) >= 24)

    def _import_for_board(self):
        self.waiting_for_lens = self.waiting_for_lens or "board"
        self.show_method("reuse")

    def _controls(self):
        busy = self.pending is not None
        sampling = self.clock.isActive()
        self.pages.setDisabled(busy)
        self.actions.setDisabled(busy)
        self.change.setVisible(self.page != "home")
        self.change.setEnabled(not busy and not sampling)
        self.review.setVisible(
            self.page != "review" and bool(self.proposal or self.undo_stack or self.current[0])
        )
        self.review.setEnabled(not busy and not sampling)
        self.review.setText(
            "查看候选"
            if self.proposal and self.proposal[1]["version"] != self.current[1].get("version")
            else "管理标定"
        )
        self.undo_btn.setVisible(bool(self.undo_stack))
        self.clear_btn.setVisible(bool(self.current[0]))
        self.reuse_current.setVisible(bool(self.current[0]))
        self.load_project.setVisible(bool(self.available.count() and self.loaded))
        self.open_file.setVisible(bool(self.available.count() or self.loaded))
        self.available.setVisible(bool(self.available.count()))
        self.export_btn.setVisible(bool(self.proposal))
        self.check_btn.setVisible(bool(self.proposal and self.proposal[1]["scale"]))
        self.import_options.setVisible(bool(self.loaded))
        self.metres.setVisible(bool(self.loaded and not self.loaded[1]))
        self.ground.setVisible(bool(self.loaded and not self.loaded[1]))
        can_apply = bool(self.proposal and self.proposal[1]["version"] != self.current[1].get("version"))
        self.confirmed.setVisible(can_apply)
        self.apply_btn.setVisible(self.page == "review" and can_apply)
        self.apply_btn.setEnabled(can_apply and self.confirmed.isChecked())
        self.next_btn.setVisible(self.page != "review" or not can_apply)
        self.extra.hide()
        if self.page == "home":
            return
        self.next_btn.setEnabled(True)
        if self.page == "reuse":
            if self.loaded:
                self.next_btn.setText("载入内参并继续" if self.waiting_for_lens else "建立复用候选")
                self.next_btn.setEnabled(self.accept_lens.isChecked())
                self.extra.setText("只用内参")
                self.extra.setEnabled(self.accept_lens.isChecked())
                self.extra.setVisible(not self.waiting_for_lens)
            else:
                self.next_btn.setText("载入项目参数" if self.available.count() else "打开文件…")
        elif self.page == "board":
            caption, action = self._board_action()
            sampling = self.auto_timer.isActive()
            self.next_btn.setText("结束采集" if sampling else caption)
            if not sampling and action in (self._board, self._lens):
                self.extra.setText("手动采集")
                self.extra.setEnabled(not self._full())
                self.extra.show()
        elif self.page == "lens":
            self.extra.setText("载入已有参数")
            self.extra.setEnabled(True)
            self.extra.show()
            self.next_btn.setText("用标定板采集")
        elif self.page == "scene":
            self.joint.setEnabled(bool(self.space_series.records))
            self.joint.setToolTip("使用场景点和共同板位" if self.space_series.records else "请先采集共同板位")
            self.next_btn.setText(("计算联合候选" if self.joint.isChecked() else "计算场景候选")
                                  if self.scene.pixels else "截取各路画面")
        elif self.page == "body":
            self.next_btn.setEnabled(self.body_ready or sampling or len(self.frames) >= 24)
            self.next_btn.setText(
                "结束采集"
                if sampling
                else "计算人体候选"
                if len(self.frames) >= 24
                else "重新采集"
                if self.frames
                else "采集动作"
            )
            if self.frames and not sampling and len(self.frames) >= 24:
                self.extra.setText("重新采集")
                self.extra.setEnabled(True)
                self.extra.show()
        elif self.page == "check":
            self.next_btn.setText("核对长度" if self.reference.pixels else "截取各路画面")
        elif self.page == "review":
            self.next_btn.setText("完成")

    def _continue(self):
        if self.page == "home":
            self._refresh_preview()
            if self.options.isHidden():
                if self.next_btn.isEnabled():
                    self._request(self.monoRequested)
            else:
                self.show_method(self.selected)
        elif self.page == "board":
            if self.auto_timer.isActive():
                return self._toggle_auto()
            _, action = self._board_action()
            action()
        elif self.page == "lens":
            self.show_method("board")
        elif self.page == "reuse":
            if self.loaded:
                self._prepare_import(not self.waiting_for_lens)
            elif self.available.count():
                self._read(self.available.currentData())
            else:
                self._select_file()
        elif self.page == "scene":
            (self._fit_scene if self.scene.pixels else self._freeze_scene)()
        elif self.page == "body":
            (self._body if not self.clock.isActive() and len(self.frames) >= 24 else self._toggle_samples)()
        elif self.page == "check":
            (self._verify if self.reference.pixels else self._freeze)()
        elif self.page == "review":
            self.close()

    def _secondary(self):
        if self.page == "reuse":
            self._prepare_import(False)
        elif self.page == "board":
            self._capture()
        elif self.page == "body":
            self._toggle_samples()
        elif self.page == "lens":
            self.show_method("reuse")

    def _queue_auto(self, work, target, observed, times):
        self.auto_job = self.auto_generation, target, observed, times
        job = _Solve(work)
        job.result.ready.connect(self._auto_received, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def _solve(self, work, done):
        if self.pending is not None:
            return
        self.pending = done
        self._controls()
        self.message.setText("正在处理，仍可查看画面或停录…")
        job = _Solve(work)
        job.result.ready.connect(self._finished, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def _finished(self, result, error):
        callback, self.pending = self.pending, None
        self.message.setText(error)
        if not error:
            try:
                callback(result)
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                self.message.setText(str(exc))
        self._controls()

    def _fail(self, exc):
        self.message.setText(str(exc))
        self.confirmed.setChecked(False)

    def _snapshot(self):
        snap = self.snapshot()
        return snap, profiles(snap)

    def _pick(self, prompt, save, callback):
        picker = QFileDialog(self, prompt)
        picker.setOption(QFileDialog.DontUseNativeDialog)
        picker.setWindowModality(Qt.NonModal)
        picker.setAttribute(Qt.WA_DeleteOnClose)
        if save:
            picker.setAcceptMode(QFileDialog.AcceptSave)
            picker.setDefaultSuffix("json")
            picker.setNameFilter("实时标定 (*.json)")
            picker.selectFile("标定-" + self.proposal[1]["version"][:8] + ".json")
        else:
            picker.setFileMode(QFileDialog.ExistingFile)
            picker.setNameFilter("相机参数 (*.toml *.json)")
        picker.fileSelected.connect(lambda path: callback(Path(path)))
        present_inline(self, picker)

    def _select_file(self):
        self._pick("打开相机参数", False, self._read)

    def _read(self, path):
        self.loaded = None
        self.accept_lens.setChecked(False)
        self.resized.setChecked(False)
        self.metres.setChecked(False)
        self.ground.setChecked(False)
        self.mapping.clear()
        self.mapping_toggle.setChecked(False)
        self.import_info.clear()
        self._set_proposal(None)

        def ready(data):
            self.loaded = data
            names = "、".join(f"{k}（{w} × {h}）" for k, cam in data[0].items() for w, h in [cam.size])
            self.import_info.setPlainText(f"{path.name}　{names}\n" + _review(data[1], self._snapshot()[1]))
            self.message.setText("相机位置变动后，请只用内参。")

        self._solve(lambda: read_parameters(path), ready)

    def _reuse(self):
        cameras, meta = self.current
        self.loaded = cameras, meta, None
        self.accept_lens.setChecked(False)
        self.resized.setChecked(False)
        self.mapping.clear()
        self.mapping_toggle.setChecked(False)
        self.import_info.clear()
        self._set_proposal(None)
        try:
            self.import_info.setPlainText(_summary(meta) + "\n" + _review(meta, self._snapshot()[1]))
            self.message.setText("机位移动后，请只用内参。")
        except ValueError as exc:
            self._fail(exc)

    def _use_lens(self, cameras, observed, quality, *, from_board=False):
        self.lens_from_board = from_board
        self.intrinsics = cameras
        self.observed = observed
        self.lens_quality = quality
        self.frames.clear()
        self.scene.clear()
        self.stage.model().item(1).setEnabled(True)
        self.stage.setCurrentIndex(1)

    def _prepare_import(self, full):
        if not getattr(self, "loaded", None):
            return self._fail("请先载入项目参数或打开文件。")
        if not self.accept_lens.isChecked():
            return self._fail("请先核对镜头、对焦、变焦和视场。")
        try:
            cameras, old, digest = self.loaded
            _, observed = self._snapshot()
            mapping = {}
            for item in self.mapping.text().replace("，", ",").split(","):
                if item.strip():
                    key, _, value = item.partition("=")
                    if key.strip() not in observed or value.strip() not in cameras:
                        raise ValueError("请按 当前机位=文件机位 填写，各路用逗号分隔")
                    mapping[key.strip()] = value.strip()
            adjusted = match_parameters(
                cameras, old, observed, resize=self.resized.isChecked(), mapping=mapping, only_lens=not full
            )
            quality = {
                "file_sha256": digest,
                "mapping": mapping,
                "original_sizes": {k: list(c.size) for k, c in cameras.items()},
                "previous_version": old.get("version"),
            }
            if old:
                quality["rechecked_changes"] = {}
                for name, now in observed.items():
                    before = old["profiles"][mapping.get(name, name)]
                    quality["rechecked_changes"][name] = sorted(
                        k for k in before.keys() | now.keys() if before.get(k) != now.get(k)
                    )
            self.lens_series = BoardSeries()
            self.space_series = BoardSeries()
            self.joint.setChecked(False)
            self.origin_index = None
            self.flat.setChecked(False)
            self._list_boards()
            self._use_lens(adjusted, observed, quality)
            if full:
                self._set_proposal(
                    candidate(
                        adjusted,
                        observed,
                        "沿用实时标定" if old else "导入相机参数",
                        quality,
                        scale=old.get("scale", self.metres.isChecked()),
                        vertical=old.get("vertical", self.ground.isChecked()),
                        floor=old.get("floor", self.ground.isChecked()),
                    )
                )
            else:
                self._set_proposal(None)
                self.selected = "board"
                self.show_method(self.waiting_for_lens or "home")
                self.waiting_for_lens = None
                self.message.setText("内参已载入，请继续确定机位关系。")
        except (KeyError, TypeError, ValueError) as exc:
            self._fail(exc)

    def _freeze_scene(self):
        try:
            snap, observed = self._snapshot()
            rows = self.scene_xyz.toPlainText().replace(",", " ").replace("，", " ").splitlines()
            points = np.array([row.split() for row in rows if row.strip()], float)
        except (TypeError, ValueError):
            return self._fail("请检查机位状态并按每行三个数字填写坐标。")
        if len(self.intrinsics) < 2 or observed != self.observed:
            return self._fail("请先确认各路镜头内参。")
        if not 6 <= len(points) <= 100 or points.shape[1:] != (3,):
            return self._fail("需要 6 至 100 行实测点，每行三个数字。")
        self.scene_coords = points * 1000
        self.scene.freeze(snap, self.intrinsics, len(points))
        self._controls()
        self.message.setText("依次点选实测位置，完成后切换机位。")

    def _fit_scene(self):
        if not self.scene.pixels:
            return self._fail("请填写坐标并截取各路画面。")
        cameras, pixels, xyz = (
            self.intrinsics,
            {k: v.copy() for k, v in self.scene.pixels.items()},
            self.scene_coords,
        )
        ground = self.scene_ground.isChecked()
        joint = self.joint.isChecked()
        placements = self.space_series.records.copy()
        try:
            if self._snapshot()[1] != self.observed:
                raise ValueError("机位或成像设置已变，请重新核对镜头内参并截取画面")
            if joint:
                if not self.measured.isChecked() or not placements:
                    raise ValueError("请先用已实测边长的标定板采集共同板位")
                self.space_series.check(self._target(), self.observed)
        except ValueError as exc:
            return self._fail(exc)

        lens_quality = self.lens_quality

        def solve():
            scene = fit_scene(cameras, pixels, xyz, allow_hidden=True, lens_quality=lens_quality)
            if joint:
                return [fit_board_scene(scene, placements), scene]
            return [scene]

        def ready(result):
            options = []
            for fitted, quality in result:
                quality.update(intrinsics=self.lens_quality, axes="measured_xyz")
                name = "实测场景点"
                if "board_fit" in quality:
                    quality.update(target=asdict(self.space_series.target), arrival_s=self.space_series.times)
                    name = "标定板与场景点"
                options.append(candidate(fitted, self.observed, name, quality,
                                         scale=True, vertical=ground, floor=ground))
            self._set_proposal(options[0], options=options)

        self._solve(solve, ready)

    def _toggle_samples(self):
        if self.clock.isActive():
            self.clock.stop()
            self._controls()
            return
        if len(self.intrinsics) < 2:
            return self._fail("请先载入至少两台相机的内参。")
        self.frames.clear()
        self.started = monotonic()
        self.clock.start()
        self._controls()
        self._observe()

    def _observe(self):
        previous = self.frames[-1] if self.frames else None
        try:
            group = motion_sample(self.motion_snapshot(), self.observed, previous)
            if group:
                self.frames.append(group)
            self.message.setText("" if group else "正在等待通过时间检查的新骨架。")
        except (ValueError, KeyError, TypeError) as exc:
            self._fail(exc)
        self.sample_info.setText(f"采集 {len(self.frames)} 组　至少需要 24 组。请覆盖不同高度与深度。")
        if len(self.frames) >= 120 or monotonic() - self.started >= 25:
            self._toggle_samples()

    def _body(self):
        if self.clock.isActive():
            self._toggle_samples()
        try:
            baseline = float(self.baseline.text()) if self.baseline.text().strip() else None
        except ValueError:
            return self._fail("请以米为单位填写距离，未知时留空。")
        cameras, frames = self.intrinsics, self.frames[:]
        active, meta = self.current
        valid = usable_cameras(active, meta, self.snapshot())

        def fit():
            fitted, quality = fit_motion(cameras, frames, baseline)
            if set(valid) == set(cameras):
                quality["active_comparison"] = held_out(valid, frames[quality["fitted_groups"] :])
            return fitted, quality

        def ready(result):
            fitted, quality = result
            quality.update(
                intrinsics=self.lens_quality,
                frame_times_s={name: [g[name][0] for g in frames] for name in cameras},
            )
            self._set_proposal(
                candidate(fitted, self.observed, "人体辅助", quality, scale=baseline is not None)
            )

        self._solve(fit, ready)

    def _switch_proposal(self, index):
        if 0 <= index < len(self.alternatives):
            self._set_proposal(self.alternatives[index], options=self.alternatives)

    def _set_proposal(self, proposal, *, review=True, options=None):
        self.proposal = proposal
        self.alternatives = options or []
        self.compare.blockSignals(True)
        self.compare.clear()
        for i, option in enumerate(self.alternatives):
            self.compare.addItem(option[1]["source"])
            if option is proposal:
                self.compare.setCurrentIndex(i)
        self.compare.blockSignals(False)
        self.compare.setVisible(len(self.alternatives) > 1)
        self.confirmed.setChecked(False)
        self.reference.clear()
        self.message.clear()
        if proposal and review:
            self.show_method("review")
        self._controls()

    def _freeze(self):
        if not self.proposal or not self.proposal[1]["scale"]:
            return self._fail("请先建立有实测尺度的候选。")
        cameras, meta = self.proposal
        snap = self.snapshot()
        issues = camera_issues(cameras, meta, snap)
        if issues:
            return self._fail("　".join(f"{k} {v}" for k, v in issues.items()))
        self.reference.freeze(snap, cameras, 2)
        self._controls()
        self.message.setText("逐路选择同一段的 A、B 点。截取的画面不会写入项目。")

    def _verify(self):
        if not self.reference.pixels:
            return self._fail("请先截取各路画面。")
        cameras, meta = self.proposal
        try:
            raw = self.world.text().strip().replace(",", " ").replace("，", " ")
            coords = np.asarray(raw.split(), float).reshape(2, 3) if raw else None
            length = float(self.length.text())
            if coords is not None and "scene_mm" in meta["quality"]:
                fitted = np.asarray(meta["quality"]["scene_mm"])
                if np.any(np.linalg.norm(fitted[:, None] - coords, axis=2) < 1e-6):
                    raise ValueError("该位置已用于求解，请另选独立实测点。")
            result = check_reference(cameras, self.reference.pixels, length, coords)
        except (ValueError, TypeError) as exc:
            return self._fail(str(exc) if "请" in str(exc) else "请核对长度和两个端点的六个坐标。")
        current, previous = self.current
        if (
            set(current) == set(cameras)
            and previous.get("scale")
            and not camera_issues(current, previous, self.snapshot())
        ):
            try:
                result["active_error_mm"] = check_reference(current, self.reference.pixels, length)[
                    "error_mm"
                ]
                result["active_version"] = previous["version"]
            except ValueError:
                self.message.setText("旧标定未通过同一段的交会检查。")
        options = self.alternatives.copy()
        for other in options:
            if other is self.proposal:
                continue
            try:
                result["other_error_mm"] = check_reference(other[0], self.reference.pixels, length)["error_mm"]
                result["other_source"] = other[1]["source"]
                result["other_version"] = other[1]["version"]
            except ValueError:
                pass
        quality = dict(meta["quality"])
        quality["checks"] = [*quality.get("checks", []), result]
        checked = candidate(cameras, meta["profiles"], meta["source"], quality, scale=True,
                            vertical=meta["vertical"], floor=meta["floor"])
        if options:
            options[self.compare.currentIndex()] = checked
        self._set_proposal(checked, options=options)
        self.details.verticalScrollBar().setValue(self.details.verticalScrollBar().maximum())
        self.message.setText("长度核对未参与拟合。静态长度误差不能代替动态人体测量误差。")

    def set_active(self, cameras, meta):
        self.current = cameras, meta
        if not cameras:
            self.active.setText("当前未启用空间标定。查看画面、录像和二维分析可直接使用。")
        else:
            issues = camera_issues(cameras, meta, self.snapshot())
            self.active.setText(
                "当前　" + _summary(meta) + "".join(f"　{camera_name(k)} {v}" for k, v in issues.items())
            )
            if not issues:
                self._use_lens(cameras, meta["profiles"], {"previous_version": meta["version"]})
            if not self.proposal:
                self._set_proposal((cameras, meta), review=False)
            if self.page == "home":
                self._select("reuse")
        if self.page == "review":
            self._update_review()
        self._controls()

    def _commit(self, cameras, meta):
        try:
            self.on_apply(cameras, meta)
        except (OSError, ValueError, RuntimeError) as exc:
            self._fail(f"未能应用标定，请核对当前试次与保存目录。{exc}")
            return False
        return True

    def _apply(self):
        if self.pending or self.page != "review" or not self.proposal or not self.confirmed.isChecked():
            return
        cameras, meta = self.proposal
        issues = camera_issues(cameras, meta, self.snapshot())
        if issues:
            return self._fail("　".join(f"{k} {v}" for k, v in issues.items()))
        if not self._commit(cameras, meta):
            return
        self.undo_stack.append(self.current)
        self.set_active(cameras, meta)
        self.confirmed.setChecked(False)
        self.message.clear()

    def _clear(self):
        if not self._commit({}, {}):
            return
        self.undo_stack.append(self.current)
        self.set_active({}, {})
        self.message.setText("已停用空间标定。")

    def _undo(self):
        cameras, meta = self.undo_stack[-1]
        issues = camera_issues(cameras, meta, self.snapshot())
        if issues:
            return self._fail("旧标定已不适用，请停用并重新核对。")
        if not self._commit(cameras, meta):
            return
        self.undo_stack.pop()
        self.set_active(cameras, meta)
        self.message.setText("已撤销上次操作。")

    def _export(self):
        data = json.dumps(self.proposal[1], indent=2, ensure_ascii=False, allow_nan=False)

        def save(path):
            if path.suffix.lower() != ".json":
                return self._fail("请使用 .json 扩展名。")
            try:
                with path.open("x", encoding="utf-8") as out:
                    out.write(data)
            except FileExistsError:
                return self._fail("文件已存在，请换一个新名称。")
            except OSError:
                return self._fail("保存未完成，请核对目录权限与磁盘空间。")
            self.message.setText("已另存 " + path.name)

        self._pick("另存候选，不覆盖已有文件", True, save)

    def done(self, result):
        self.clock.stop()
        self._pause_auto()
        super().done(result)

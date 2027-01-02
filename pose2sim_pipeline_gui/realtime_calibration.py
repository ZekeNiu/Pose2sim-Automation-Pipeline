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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .inline_panel import present_inline
from .lab_ui import (
    box,
    btn,
    check,
    col,
    combo,
    edit,
    form,
    label,
    line,
    note,
    scroll,
    tabs,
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
    Target,
    detect,
    fit_board,
    fit_intrinsics,
    fit_motion,
    fit_scene,
    held_out,
    motion_sample,
)

__all__ = ["CalibrationDialog", "usable_cameras", "restore_cameras", "camera_issues"]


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
        except Exception as exc:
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
        self.preview.changed.connect(self._count)
        self.count = label("待截取", "muted")
        self.hidden_point = btn("不可见", self._skip)
        self.hidden_point.hide()
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(
            box(
                btn("截取各路画面", on_capture),
                self.view,
                self.count,
                self.hidden_point,
                btn("退一点", self._back),
                btn("重选本路", self._restart),
            )
        )
        body.addWidget(self.preview, 1)

    def clear(self):
        self.view.clear()
        self.frames.clear()
        self.pixels.clear()
        self.preview.image = QImage()
        self.preview.points = []
        self.preview.update()
        self.count.setText("待截取")

    def freeze(self, snap, cameras, limit):
        self.clear()
        self.frames = {k: snap[k]["image"].copy() for k in cameras}
        self.pixels = {k: [] for k in cameras}
        self.preview.limit = limit
        self.hidden_point.setVisible(limit > 2)
        self.view.addItems(list(self.frames))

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
        n=len(self.preview.points)
        self.hidden_point.setEnabled(n < self.preview.limit)
        step=f"请选第 {n+1} 点　" if n < self.preview.limit and self.preview.limit>2 else ""
        self.count.setText(f"{step}已选 {done} / {len(self.pixels)} 路")


def _summary(meta):
    if not meta:
        return "尚未选择"
    scale = "米制" if meta["scale"] else "相对尺度"
    vertical = "有竖直依据" if meta["vertical"] else "竖直待核对"
    return f"{meta['source']}　{len(meta['cameras'])} 路 · {scale} · {vertical}　{meta['version'][:8]}"


def _describe(meta):
    lines = [_summary(meta)]
    quality = meta["quality"]
    if "scene_mm" in quality:
        lines.append(f"场景点 {len(quality['scene_mm'])} 个　拟合重投影误差（中位数 / P95）")
    if "placements" in quality:
        lines.append(f"静止板位 {quality['placements']} 组　拟合重投影误差（中位数 / P95）")
    if "held_out" in quality:
        lines.append(
            f"求解 {quality['fitted_groups']} 组　留出 {quality['held_out_groups']} 组"
            "　留出重投影误差（中位数 / P95）"
        )
    for k, r in (quality.get("fit") or quality.get("held_out") or {}).items():
        lines.append(f"{k}　{r['median_px']:.2f} / {r['p95_px']:.2f} px")
    if "active_comparison" in quality:
        lines.append("同一留出动作 · 当前标定")
        for k, r in quality["active_comparison"].items():
            lines.append(f"{k}　{r['median_px']:.2f} / {r['p95_px']:.2f} px")
    if "checks" in quality:
        checks = quality["checks"]
        median, p95 = np.percentile([abs(c["error_mm"]) for c in checks], (50, 95))
        lines.append(f"另测 {len(checks)} 段　长度绝对误差中位数 / P95　{median:.1f} / {p95:.1f} mm")
        latest = checks[-1]
        lines.append(f"最近一段　重建 {latest['measured_mm']:.1f} mm　差值 {latest['error_mm']:+.1f} mm")
        if "delta_mm" in latest:
            for tag, delta in zip("AB", latest["delta_mm"]):
                lines.append(f"{tag} 点 X / Y / Z 差值　" + " / ".join(f"{v:+.1f}" for v in delta) + " mm")
        if "active_error_mm" in latest:
            lines.append(f"同一段 · 当前标定长度差值 {latest['active_error_mm']:+.1f} mm")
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
        lines.append(f"{name}　{reason}")
    return "\n".join(lines)


class CalibrationDialog(QDialog):
    """Nothing is written to a project. Export creates a new file on request."""

    def __init__(self, parent, project_dir: Path | None, snapshot, apply):
        super().__init__(parent)
        self.setWindowTitle("MotionLab · 空间标定")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        bounds = self.screen().availableGeometry()
        self.resize(min(840, bounds.width() - 48), min(730, bounds.height() - 54))
        self.snapshot, self.on_apply = snapshot, apply
        self.project_dir = project_dir
        self.current = ({}, {})
        self.proposal = None
        self.undo_stack = []
        self.intrinsics = {}
        self.observed = {}
        self.lens_quality = {}
        self.placements = []
        self.samples = {}
        self.target = None
        self.frames = []
        self.pending = None
        self.clock = QTimer(self)
        self.clock.setInterval(70)
        self.clock.timeout.connect(self._observe)
        self.active = note("当前未启用空间标定。监看、录像和二维分析可直接使用。")
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFixedHeight(78)
        self.details.hide()
        self.details.textChanged.connect(lambda: self.details.setVisible(bool(self.details.toPlainText())))
        self.message = label("", "status", True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lens_info = note("当前没有镜头内参。可载入已有参数，或在「标定板」采集。")
        self.pages = QStackedWidget()
        for page in (
            self._reuse_page(),
            self._board_page(),
            self._scene_page(),
            self._body_page(),
            self._check_page(),
        ):
            self.pages.addWidget(scroll(page))
        self.nav, self.tab_buttons = tabs(
            ["复用与导入", "标定板", "场景点", "人体辅助", "独立核对"], self.pages.setCurrentIndex
        )
        self.pages.currentChanged.connect(lambda _index: self.message.clear())
        self.confirmed = check("已核对本次设备、机位、镜头、视场和坐标方向")
        self.confirmed.toggled.connect(self._controls)
        self.apply_btn = btn("应用到本次监看", self._apply, primary=True)
        self.undo_btn = btn("撤销应用", self._undo)
        self.export_btn = btn("另存候选", self._export)
        self.clear_btn = btn("停用标定", self._clear)
        self.actions = box(self.undo_btn, self.clear_btn, self.export_btn, None, self.apply_btn)
        body = QVBoxLayout(self)
        body.setContentsMargins(8, 6, 8, 6)
        body.setSpacing(8)
        for w in (
            box(label("空间标定", "heading"), None, self.nav, btn("返回", self.close,kind="flat")),
            self.active,
            self.lens_info,
            self.pages,
            line(),
            self.details,
            self.message,
            self.confirmed,
            self.actions,
        ):
            body.addWidget(w, int(w is self.pages))
        for button in self.findChildren(type(self.apply_btn)):
            button.setAutoDefault(False)
        self._controls()

    def _reuse_page(self):
        self.available = combo([])
        if self.project_dir:
            folder = self.project_dir / "calibration"
            for p in sorted(folder.glob("*.toml")):
                self.available.addItem(p.name, p)
            for p in sorted((self.project_dir / "source/realtime").glob("*/session.json")):
                self.available.addItem("实时记录 · " + p.parent.name, p)
            for p in sorted((self.project_dir / "source/realtime").glob("*/calibration_*.json")):
                self.available.addItem("实时标定 · " + p.stem.partition("_")[-1], p)
        self.available.setPlaceholderText("项目中暂无标定" if self.project_dir else "未关联项目")
        self.mapping = edit(hint="同名留空。不同名可填 cam01=cam_0, cam02=cam_1")
        self.resized = check("已用四周参照物确认方向、视场和裁切相同，允许等比换算")
        self.metres = check("已核实外参平移单位为米")
        self.ground = check("已核实 Z 轴向上，地面为 Z = 0")
        self.accept_lens = check("已核对镜头、对焦、变焦、分辨率与畸变设置")
        self.reuse_current = btn("核对现用参数", self._reuse)
        project = btn("载入项目参数", lambda: self._read(self.available.currentData()))
        project.setEnabled(bool(self.available.count()))
        return col(
            note(
                "选择项目参数，或打开 Pose2Sim / Caliscope 的 TOML、实时标定 JSON。"
                "手机准备录像后，请在机位就绪时核对现用参数。机位移动后请只用内参。"
            ),
            box(self.available, project, self.reuse_current, btn("打开文件…", self._select_file)),
            self.mapping,
            self.accept_lens,
            self.resized,
            box(self.metres, self.ground, None),
            box(
                btn("只用内参", lambda: self._prepare_import(False)),
                btn("建立复用候选", lambda: self._prepare_import(True)),
                None,
            ),
            note("仅对已确认的 TOML 使用上方单位和方向。实时标定保留原有的尺度与方向依据。"),
            None,
        )

    def _board_page(self):
        self.kind = combo(
            [("ChArUco", "charuco"), ("棋盘格", "chess"), ("ArUco", "aruco"), ("AprilTag 36h11", "april")]
        )
        self.cols, self.rows, self.bits, self.mm = edit("7"), edit("4"), edit("4"), edit("35")
        self.flat = check("首块板平放地面，印刷面朝上")
        self.kind.currentIndexChanged.connect(self._board_options)
        self.capture_info = note("尚未采集。每个板位停稳后再采集。")
        return col(
            box(self.kind, label("实测边长（毫米）"), self.mm),
            box(label("内角点行"), self.rows, label("列"), self.cols, label("编码位数"), self.bits),
            note(
                "ChArUco 标记边长为方格的 75%，字典大小 250。单个标记量黑边外沿，只能求外参。"
                "棋盘格求外参请用内角点行列一奇一偶、左上角为黑色的板。"
            ),
            box(btn("采集板面", self._capture), btn("清空板位", self._reset), self.flat, None),
            self.capture_info,
            box(btn("计算镜头内参", self._lens), btn("计算外参候选", self._board), None),
            note(
                "内参需至少 10 组，覆盖四角、距离和倾角。已有可靠内参时，"
                "各路同看一块静止板即可快速求外参。增加板位后重复计算可联合精化。"
                "首块板左上角为原点，X 向右，Y 向板面上方。"
            ),
            None,
        )

    def _board_options(self):
        kind = self.kind.currentData()
        self.cols.setEnabled(kind in ("chess", "charuco"))
        self.rows.setEnabled(self.cols.isEnabled())
        self.bits.setEnabled(kind in ("charuco", "aruco"))

    def _scene_page(self):
        self.scene = _Landmarks(self._freeze_scene)
        self.scene.preview.empty_hint = "截取各路画面后，按场景点行号点选"
        self.scene_xyz = QPlainTextEdit()
        self.scene_xyz.setFixedHeight(86)
        self.scene_xyz.setPlaceholderText("每行一个实测点，按 X Y Z 输入，单位为米")
        self.scene_xyz.textChanged.connect(self.scene.clear)
        self.scene_ground = check("Z 轴向上，地面为 Z = 0")
        return col(
            note(
                "填写至少 6 个分散的实测点，尽量覆盖不同高度、距离与方向。"
                "逐路按行号点选，遮挡时选「不可见」。每路至少六点可见。滚轮缩放，右击复位。"
            ),
            box(
                (self.scene_xyz, 1),
                col(label("场景坐标（米）", "muted"), self.scene_ground, btn("计算场景候选", self._fit_scene)),
            ),
            (self.scene, 1),
        )

    def _body_page(self):
        self.baseline = edit(hint="可留空，留空仅保留相对尺度")
        self.body_btn = btn("采集动作", self._toggle_samples)
        self.sample_info = note("只采集本次求解需要的关键点，不保存画面。")
        return col(
            label("沿共同视野走动", "heading"),
            note(
                "先载入可靠内参并开启二维骨架。让一人走向镜头、侧移和伸展手臂，"
                "保持各路可见。最后四分之一动作只用于检查。"
            ),
            form(("前两台镜头中心间距（米）", self.baseline)),
            box(self.body_btn, btn("计算人体候选", self._body), None),
            self.sample_info,
            note(
                "各路时差与两路校时不确定度之和须在 20 毫秒内。人体辅助结果以第一台相机为参考，"
                "无法确定地面和竖直方向。请用不同于定标的实测长度另行核对。"
            ),
            None,
        )

    def _check_page(self):
        self.reference = _Landmarks(self._freeze)
        self.length = edit(hint="实测长度（毫米）")
        self.world = edit(hint="可选，两个端点的实测 X Y Z（毫米），共六个数")
        return col(
            note("另放一件未参与求解的静止标尺，按相同次序逐路点选 A、B。在不同高度、方向和深度重复检查。"),
            (self.reference, 1),
            box((self.length, 1), (self.world, 2), btn("核对长度", self._verify)),
        )

    def _controls(self):
        busy = self.pending is not None
        self.pages.setDisabled(busy)
        self.actions.setDisabled(busy)
        self.actions.setVisible(bool(self.proposal or self.current[0] or self.undo_stack))
        self.confirmed.setVisible(bool(self.proposal))
        self.clear_btn.setVisible(bool(self.current[0]))
        self.undo_btn.setVisible(bool(self.undo_stack))
        self.nav.setDisabled(busy or self.clock.isActive())
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.clear_btn.setEnabled(bool(self.current[0]))
        self.reuse_current.setEnabled(bool(self.current[0]))
        self.export_btn.setEnabled(bool(self.proposal))
        self.confirmed.setEnabled(bool(self.proposal))
        self.apply_btn.setEnabled(
            bool(
                self.proposal
                and self.confirmed.isChecked()
                and self.proposal[1]["version"] != self.current[1].get("version")
            )
        )

    def _solve(self, work, done):
        if self.pending is not None:
            return
        self.pending = done
        self._controls()
        self.message.setText("正在处理，可继续监看或停录…")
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
        self._set_proposal(None)

        def ready(data):
            self.loaded = data
            names = "、".join(f"{k}（{w} × {h}）" for k, cam in data[0].items() for w, h in [cam.size])
            self.details.setPlainText(f"{path.name}　{names}\n" + _review(data[1], self._snapshot()[1]))
            self.message.setText("核对参数后，选择「只用内参」或「建立复用候选」。")

        self._solve(lambda: read_parameters(path), ready)

    def _reuse(self):
        cameras, meta = self.current
        self.loaded = cameras, meta, None
        self.accept_lens.setChecked(False)
        self.resized.setChecked(False)
        self.mapping.clear()
        self._set_proposal(None)
        try:
            self.details.setPlainText(_summary(meta) + "\n" + _review(meta, self._snapshot()[1]))
            self.message.setText("核对无误后建立复用候选。机位移动后请只用内参，重新采集板位或动作。")
        except ValueError as exc:
            self._fail(exc)

    def _use_lens(self, cameras, observed, quality):
        self.intrinsics = cameras
        self.observed = observed
        self.lens_quality = quality
        self.frames.clear()
        self.scene.clear()
        self.lens_info.setText(
            "已载入内参　" + "　".join(f"{k} · {v.size[0]} × {v.size[1]}" for k, v in cameras.items())
        )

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
            quality = dict(
                file_sha256=digest,
                mapping=mapping,
                original_sizes={k: list(c.size) for k, c in cameras.items()},
                previous_version=old.get("version"),
            )
            if old:
                quality["rechecked_changes"] = {}
                for name, now in observed.items():
                    before = old["profiles"][mapping.get(name, name)]
                    quality["rechecked_changes"][name] = sorted(
                        k for k in before.keys() | now.keys() if before.get(k) != now.get(k)
                    )
            self._reset()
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
                self.message.setText("内参已载入。可通过标定板或人体动作求新外参。")
        except (KeyError, TypeError, ValueError) as exc:
            self._fail(exc)

    def _reset(self):
        self.placements.clear()
        self.samples.clear()
        self.target = None
        self.capture_info.setText("尚未采集板位。")

    def _target(self):
        return Target(
            self.kind.currentData(),
            int(self.cols.text()) if self.cols.isEnabled() else 7,
            int(self.rows.text()) if self.rows.isEnabled() else 4,
            float(self.mm.text()),
            int(self.bits.text()) if self.bits.isEnabled() else 4,
        )

    def _capture(self):
        try:
            target = self._target()
            snap, observed = self._snapshot()
            if self.target and (target != self.target or observed != self.capture_profiles):
                raise ValueError("板型、机位或成像设置已变，请先清空旧板位")
            if sum(map(len, self.samples.values())) >= 24 * len(observed):
                raise ValueError("已有 24 组板位，请先计算或清空")
            images = {k: v["image"].copy() for k, v in snap.items()}
        except ValueError as exc:
            return self._fail(exc)

        def detect_all():
            views, failures = {}, []
            for key, frame in images.items():
                try:
                    views[key] = detect(frame, target)
                except ValueError as exc:
                    failures.append(f"{key}　{exc}")
            if not views:
                raise ValueError("　".join(failures))
            return views, failures

        def receive(result):
            views, failures = result
            self.target = target
            self.capture_profiles = observed
            if not failures:
                self.placements.append(views)
            for k, detection in views.items():
                self.samples.setdefault(k, []).append(detection)
            self.capture_info.setText(
                f"共同板位 {len(self.placements)} 组　内参画面　"
                + "　".join(f"{k} · {len(self.samples.get(k, []))} 幅" for k in images)
            )
            if failures:
                self.message.setText("本次仅将成功机位计入内参。 " + "　".join(failures))

        self._solve(detect_all, receive)
        if target.kind == "chess":
            self.message.setText("正在逐路识别棋盘格，之前的板位已保留。可继续监看或停录。")

    def _lens(self):
        if not self.samples or self.samples.keys() != self.capture_profiles.keys():
            return self._fail("请采集不同位置与倾角的板面。")
        try:
            if self._target() != self.target:
                raise ValueError
        except ValueError:
            return self._fail("板型或边长与采集时不同，请恢复配置或清空后重采。")
        samples = self.samples.copy()
        observed = self.capture_profiles

        def ready(results):
            self._use_lens(
                {k: item[0] for k, item in results.items()}, observed, {k: item[1] for k, item in results.items()}
            )
            self._set_proposal(None)
            self.message.setText(
                "镜头内参已就绪。重投影均方根　"
                + "　".join(f"{k} · {v[1]['rms_px']:.2f} px" for k, v in results.items())
            )

        self._solve(lambda: {k: fit_intrinsics(observed[k]["size"], v) for k, v in samples.items()}, ready)

    def _board(self):
        if not self.placements or self.capture_profiles != self.observed:
            return self._fail("请先为当前机位载入内参，并采集共同静止板位。")
        placements, cameras = list(self.placements), self.intrinsics
        target = asdict(self.target)
        try:
            if self._target() != self.target:
                raise ValueError
        except ValueError:
            return self._fail("板型或边长与采集时不同，请恢复配置或清空后重采。")
        if self.target.kind == "chess" and (self.target.cols + self.target.rows) % 2 == 0:
            return self._fail("该棋盘旋转半圈后无法辨别方向，请改用 ChArUco 或内角点一奇一偶的板。")
        flat = self.flat.isChecked()

        def ready(result):
            fitted, quality = result
            quality.update(target=target, intrinsics=self.lens_quality, axes="board_x_right_y_up")
            self._set_proposal(
                candidate(fitted, self.observed, "标定板", quality, scale=True, vertical=flat, floor=flat)
            )

        self._solve(lambda: fit_board(cameras, placements), ready)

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
        self.message.setText("依次点选实测位置，完成后切换机位。")

    def _fit_scene(self):
        if not self.scene.pixels:
            return self._fail("请填写坐标并截取各路画面。")
        cameras, pixels, xyz = self.intrinsics, {k: v.copy() for k, v in self.scene.pixels.items()}, self.scene_coords
        ground = self.scene_ground.isChecked()

        def ready(result):
            fitted, quality = result
            quality.update(intrinsics=self.lens_quality, axes="measured_xyz")
            self._set_proposal(
                candidate(fitted, self.observed, "实测场景点", quality, scale=True, vertical=ground, floor=ground)
            )

        self._solve(lambda: fit_scene(cameras, pixels, xyz, allow_hidden=True), ready)

    def _toggle_samples(self):
        if self.clock.isActive():
            self.clock.stop()
            self.body_btn.setText("重新采集")
            self._controls()
            return
        if len(self.intrinsics) < 2:
            return self._fail("请先载入至少两台相机的内参。")
        self.frames.clear()
        self.started = monotonic()
        self.body_btn.setText("结束采集")
        self.clock.start()
        self._controls()
        self._observe()

    def _observe(self):
        previous = self.frames[-1] if self.frames else None
        try:
            group = motion_sample(self.snapshot(), self.observed, previous)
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
            self._set_proposal(candidate(fitted, self.observed, "人体辅助", quality, scale=baseline is not None))

        self._solve(fit, ready)

    def _set_proposal(self, proposal):
        self.proposal = proposal
        self.confirmed.setChecked(False)
        self.reference.clear()
        self.details.setPlainText(("候选　" + _describe(proposal[1])) if proposal else "")
        self.message.setText("请核对机位。重投影误差只能说明画面间的一致性。" if proposal else "")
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
                result["active_error_mm"] = check_reference(current, self.reference.pixels, length)["error_mm"]
                result["active_version"] = previous["version"]
            except ValueError:
                self.message.setText("旧标定未通过同一段的交会检查。")
        quality = dict(meta["quality"])
        quality["checks"] = [*quality.get("checks", []), result]
        self._set_proposal(
            candidate(
                cameras,
                meta["profiles"],
                meta["source"],
                quality,
                scale=True,
                vertical=meta["vertical"],
                floor=meta["floor"],
            )
        )
        self.details.verticalScrollBar().setValue(self.details.verticalScrollBar().maximum())
        self.message.setText("长度核对未参与拟合。静态长度误差不能代替动态人体测量误差。")

    def set_active(self, cameras, meta):
        self.current = cameras, meta
        if not cameras:
            self.active.setText("当前未启用空间标定。监看、录像和二维分析可直接使用。")
        else:
            issues = camera_issues(cameras, meta, self.snapshot())
            self.active.setText("当前　" + _summary(meta) + "".join(f"　{k} {v}" for k, v in issues.items()))
            if not issues:
                self._use_lens(cameras, meta["profiles"], {"previous_version": meta["version"]})
            if not self.proposal:
                self._set_proposal((cameras, meta))
                self.message.setText("可另存现用标定。重新准备或重连后，请点「核对现用参数」。")
        self._controls()

    def _commit(self, cameras, meta):
        try:
            self.on_apply(cameras, meta)
        except (OSError, ValueError, RuntimeError) as exc:
            self._fail(f"未能应用标定，请核对当前试次与保存目录。{exc}")
            return False
        return True

    def _apply(self):
        if not self.proposal or not self.confirmed.isChecked():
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
        self.message.setText("已应用。几何三维还需至少两路通过时间和可见性检查。")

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
        super().done(result)

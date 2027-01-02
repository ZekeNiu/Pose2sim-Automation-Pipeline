"""Single-operator board workflow, embedded in the spatial calibration dialog."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import QApplication

from .lab_ui import box, btn, check, col, combo, edit, label
from .realtime_board import BoardSeries, StableBoard, MAX_VIEWS, coverage_hint, read_boards
from .realtime_calibration_core import candidate, difference
from .realtime_calibration_checks import lens_summary
from .realtime_calibration_fit import Target, fit_board, fit_intrinsics
from .realtime_calibration_preview import CameraPreview, camera_name


class BoardPanel:
    def _board_page(self):
        self.lens_series, self.space_series = BoardSeries(), BoardSeries()
        self.lens_from_board = False
        self.origin_index = None
        self.auto_generation = 0
        self.auto_job = None
        self.auto_timer = QTimer(self)
        self.auto_timer.setInterval(180)
        self.auto_timer.timeout.connect(self._auto_tick)
        self.stage = combo([("镜头内参", "lens"), ("共同板位", "space")])
        self.stage.model().item(1).setEnabled(False)
        self.stage.currentIndexChanged.connect(self._stage_changed)
        self.kind = combo(
            [("ChArUco", "charuco"), ("棋盘格", "chess"), ("ArUco", "aruco"), ("AprilTag 36h11", "april")]
        )
        self.cols, self.rows, self.bits, self.mm = edit("7"), edit("4"), edit("4"), edit("35")
        for control in (self.cols, self.rows, self.bits):
            control.setFixedWidth(48)
        self.mm.setMaximumWidth(78)
        self.size_label = label("")
        self.corners = box(label("内角点"), self.rows, label("行"), self.cols, label("列"), gap=4)
        self.encoding = box(label("编码"), self.bits, gap=5)
        self.measured = check("已实测边长")
        self.measured.setToolTip("未测量时只使用相对尺度")
        for control in (self.mm, self.cols, self.rows, self.bits):
            control.textChanged.connect(lambda: self.measured.setChecked(False))
        self.flat = check("原点板位平放地面，正面向上")
        self.flat.toggled.connect(self._discard_board_proposal)
        self.measured.toggled.connect(self._discard_board_proposal)
        self.kind.currentIndexChanged.connect(self._discard_board_proposal)
        for field in (self.mm, self.cols, self.rows, self.bits):
            field.textChanged.connect(self._discard_board_proposal)
        self.capture_info = label("", "status", True)
        self.board_hint = label("", "status", True)
        self.board_preview = CameraPreview()
        self.board_reset = btn("清空本组", self._reset, kind="flat")
        self.repair = btn("重采变化机位", self._renew_lenses)
        self.repair.hide()
        self.board_index = combo([])
        self.board_index.currentIndexChanged.connect(self._refresh_preview)
        self.set_origin = btn("设为原点", self._set_origin)
        self.drop_board = btn("剔除", self._drop)
        self.undo_board = btn("撤销上次", lambda: self._drop(-1))
        self.joint_btn = btn("联合场景点", self._to_joint)
        self.entries = box((self.board_index, 1), self.set_origin, self.drop_board,
                           self.undo_board, self.board_reset, gap=6)
        self.chime = check("声音提示", True)
        self.auto_btn = btn("自动采集", self._toggle_auto)
        self.screen_btn = btn("电子标定板", self._screen_board)
        self.settings_btn = btn("板型", None, kind="flat")
        self.settings_btn.setCheckable(True)
        self.settings_btn.toggled.connect(self._controls)
        self.target_fields = box((self.kind, 1), self.size_label, self.mm, self.corners, self.encoding, gap=6)
        self.coordinate_tools = box(self.flat, None, self.joint_btn)
        self.hints = box((self.board_hint, 1), self.repair)
        return col(
            box(self.stage, self.screen_btn, self.settings_btn, self.measured, None, self.chime, self.auto_btn, gap=7),
            self.target_fields,
            self.hints,
            (self.board_preview, 1),
            self.capture_info,
            self.entries,
            self.coordinate_tools,
            gap=6,
        )

    def _screen_board(self):
        if self.auto_timer.isActive():
            return
        from .screen_board import open_board
        open_board(self)

    @property
    def _common(self):
        return self.stage.currentData() == "space"

    @property
    def _series(self):
        return self.space_series if self._common else self.lens_series

    @property
    def placements(self):
        return [row for row in self._series.records if row.keys() == self._series.profiles.keys()]

    @property
    def samples(self):
        return self.lens_series.by_camera()

    def _board_options(self):
        self.measured.setChecked(False)
        kind = self.kind.currentData()
        grid = kind in ("chess", "charuco")
        code = kind in ("charuco", "aruco")
        self.corners.setVisible(grid)
        self.encoding.setVisible(code)
        self.size_label.setText("格宽 mm" if grid else "黑边外沿 mm")
        if self.more.isChecked():
            self._help()
        self._controls()

    def _stage_changed(self):
        self.repair.hide()
        self.message.clear()
        self._list_boards()

    def _list_boards(self, selected=-1):
        rows = self._series.records
        if not self.space_series.records:
            self.joint.setChecked(False)
        with QSignalBlocker(self.board_index):
            self.board_index.clear()
            for i, row in enumerate(rows):
                caption = f"板位 {i + 1}"
                if self._common and i == self.origin_index:
                    caption += "　原点"
                elif not self._common:
                    caption += "　" + "、".join(camera_name(k) for k in row)
                self.board_index.addItem(caption)
            if rows:
                self.board_index.setCurrentIndex(selected % len(rows))
        self._controls()
        if self.page == "board":
            self._refresh_preview()

    def _set_origin(self):
        i = self.board_index.currentIndex()
        if i >= 0:
            if self.origin_index != i:
                self._discard_board_proposal()
                self.flat.setChecked(False)
            self.origin_index = i
            self._list_boards(i)

    def _discard_board_proposal(self):
        if self.proposal and (self.alternatives or self.proposal[1]["source"] == "标定板"):
            self._set_proposal(None)

    def _changed_observations(self):
        # The draft is distinct from the already active session calibration.
        # Never switch or deactivate the latter as a side effect of editing.
        if self._common:
            self._discard_board_proposal()
        elif self.lens_from_board:
            self.lens_from_board = False
            self.intrinsics, self.observed, self.lens_quality = {}, {}, {}
            self.stage.model().item(1).setEnabled(False)
            self.scene.clear()
            self.frames.clear()
            self._set_proposal(None)

    def _drop(self, index=None):
        if not self._series.records:
            return
        if index is None:
            index = self.board_index.currentIndex()
        index %= len(self._series.records)
        self._series.remove(index)
        self._changed_observations()
        if self._common and self.origin_index is not None:
            if index == self.origin_index:
                self.origin_index = None
                self.flat.setChecked(False)
            elif index < self.origin_index:
                self.origin_index -= 1
        self.message.clear()
        self._list_boards(min(index, len(self._series.records) - 1))

    def _reset(self):
        self._changed_observations()
        if self._common:
            self.space_series = BoardSeries()
            self.origin_index = None
            self.flat.setChecked(False)
        else:
            self.lens_series = BoardSeries()
        self.repair.hide()
        self.message.clear()
        self._list_boards()

    def _renew_lenses(self):
        try:
            changed = self.lens_series.renew_lenses(self._snapshot()[1])
        except ValueError as exc:
            return self._fail(exc)
        if changed:
            self._changed_observations()
        self.repair.hide()
        self.message.setText("请补采 " + "、".join(map(camera_name, changed)) if changed else "成像设置一致")
        self._list_boards()

    def _target(self):
        kind = self.kind.currentData()
        try:
            return Target(
                kind,
                int(self.cols.text()) if kind in ("chess", "charuco") else 7,
                int(self.rows.text()) if kind in ("chess", "charuco") else 4,
                float(self.mm.text().strip() or ("0" if self.measured.isChecked() else "35")),
                int(self.bits.text()) if kind in ("charuco", "aruco") else 4,
            )
        except ValueError as exc:
            if "请" in str(exc):
                raise
            raise ValueError("请核对行数、列数、编码和边长") from exc

    def _board_action(self):
        common = self._common
        grid = self.kind.currentData() in ("chess", "charuco")
        auto = self.auto_timer.isActive()
        rows = self._series.records
        for field in (self.target_fields, self.stage, self.screen_btn, self.entries, self.measured, self.flat):
            field.setEnabled(not auto)
        self.entries.setVisible(bool(rows) and not auto)
        self.coordinate_tools.setVisible(common and bool(rows) and not auto)
        self.hints.setVisible(not (common and rows) or auto)
        self.settings_btn.setVisible(bool(rows) and not auto)
        self.target_fields.setVisible(not auto and (not rows or self.settings_btn.isChecked()))
        self.set_origin.setVisible(common)
        self.auto_btn.setEnabled(common or grid)
        self.auto_btn.setText("暂停采集" if auto else "继续自动采集" if rows else "自动采集")
        self.capture_info.setVisible(bool(rows))
        if not common:
            self.board_hint.setText("每路至少 10 幅。先锁定对焦，再改变板面位置、距离和倾角。")
            if not grid:
                self.board_hint.setText("单个标记只能求外参，请载入内参或改用棋盘格、ChArUco。")
                return "载入内参", self._import_for_board
            if rows:
                self.capture_info.setText(coverage_hint(self.samples, self.lens_series.profiles))
                if all(len(v) >= 10 for v in self.samples.values()):
                    return "计算镜头内参", self._lens
            return "采集板面", self._capture
        self.board_hint.setText("各机位同时看清同一块静止板。请在不同高度、深度停稳。")
        if rows:
            origin = (f"原点为板位 {self.origin_index + 1} 的左上角" if self.origin_index is not None
                      else "采集结束后选择原点" if auto else "请选择板位并设为原点")
            self.capture_info.setText(f"共同板位 {len(rows)} 组　{origin}")
            return "计算外参候选", self._board
        return "采集共同板位", self._capture

    def _board_snapshot(self):
        target = self._target()
        snap, observed = self._snapshot()
        if len(snap) < 2 or set(self.context().get("names", snap)) != snap.keys():
            raise ValueError("请等待所有机位画面更新")
        if self._common:
            if observed != self.observed:
                raise ValueError("镜头或机位设置已变化，请重新核对内参")
            if target.kind == "chess" and (target.cols + target.rows) % 2 == 0:
                raise ValueError("该棋盘旋转半圈后无法辨别方向，请改用 ChArUco 或内角点一奇一偶的板")
        elif target.kind not in ("charuco", "chess"):
            raise ValueError("请使用棋盘格或 ChArUco 采集内参")
        previous = self._series.profiles
        self.repair.setVisible(not self._common and previous.keys() == observed.keys()
                               and any(difference(previous[k], v) for k, v in observed.items()))
        self._series.check(target, observed)
        return target, snap, observed

    def _full(self):
        if self._common:
            return len(self.space_series.records) >= MAX_VIEWS
        return bool(self.samples and all(len(v) >= MAX_VIEWS for v in self.samples.values()))

    def _capture(self):
        try:
            target, snap, observed = self._board_snapshot()
            if self._full():
                raise ValueError("本组已采满，请计算或剔除板位")
            images = {k: v["image"].copy() for k, v in snap.items()}
        except ValueError as exc:
            return self._fail(exc)

        def receive(result):
            views, failures = result
            if not views or (self._common and failures):
                raise ValueError("　".join(failures))
            if self._common and len({v.tag for v in views.values()}) != 1:
                raise ValueError("请让各路看到相同编号的标记")
            if self._snapshot()[1] != observed:
                raise ValueError("采集时机位或镜头发生变化，请重新核对")
            if not self._common:
                views = {k: v for k, v in views.items() if len(self.samples.get(k, [])) < MAX_VIEWS}
            if not views:
                raise ValueError("本次检出的机位已采满，请补采其他机位")
            self._append_board(target, observed, views)
            if failures:
                self.message.setText("本次只记录检出板面的机位。 " + "　".join(failures))

        self._solve(lambda: read_boards(images, target), receive)

    def _append_board(self, target, observed, views, times=None):
        self._series.append(target, observed, views, times)
        self._changed_observations()
        # A manually captured single exterior board is an intentional placement.
        # Automatic captures never choose the coordinate frame for the operator.
        if self._common and times is None and len(self._series.records) == 1:
            self.origin_index = 0
        self._list_boards()

    def _pause_auto(self):
        self.auto_timer.stop()
        self.auto_generation += 1
        self.stability = None

    def _toggle_auto(self):
        if self.auto_timer.isActive():
            self._pause_auto()
            self.message.setText("已暂停采集")
        elif self._full():
            return self._fail("本组已采满，请计算或剔除板位")
        else:
            self.stability = StableBoard()
            self.last_frames = {}
            self.auto_profiles = None
            self.auto_timer.start()
            self.message.setText("等待板面停稳…")
            self._auto_tick()
        self._controls()

    def _auto_tick(self):
        if self.auto_job is not None or not self.auto_timer.isActive():
            return
        try:
            target, snap, observed = self._board_snapshot()
            if self.auto_profiles is not None and observed != self.auto_profiles:
                raise ValueError("成像设置已变，请核对镜头、视场与对焦锁定")
            self.auto_profiles = observed
            frames = {k: (v.get("segment"), v.get("frame", v.get("index"))) for k, v in snap.items()}
            times = {k: float(v["received_s"]) for k, v in snap.items()}
            if any(f[1] is None or self.last_frames.get(k) == f for k, f in frames.items()):
                self.message.setText("等待各路新画面")
                return
            self.last_frames = frames
            images = {k: v["image"].copy() for k, v in snap.items()}
        except (ValueError, KeyError, TypeError) as exc:
            self._pause_auto()
            self._controls()
            return self._fail(str(exc) if isinstance(exc, ValueError) else "缺少收帧时间，请手动采集")
        self._queue_auto(lambda: read_boards(images, target, auto=True), target, observed, times)

    def _auto_received(self, result, error):
        generation, target, observed, times = self.auto_job
        self.auto_job = None
        if generation != self.auto_generation or not self.auto_timer.isActive():
            return
        try:
            if error:
                raise ValueError(error)
            if self._snapshot()[1] != observed:
                raise ValueError("成像设置已变，请核对镜头、视场与对焦锁定")
            views, failures = result
            accepted, hint = self.stability.accept(views, times, observed, self._series, common=self._common)
            if accepted:
                self._append_board(target, observed, accepted, times)
                if self.chime.isChecked():
                    QApplication.beep()
                self.message.setText("已采集　" + "、".join(map(camera_name, accepted)))
                if self._full():
                    self._pause_auto()
                    self.message.setText("本组已采满")
                    self._controls()
            else:
                self.message.setText(failures[0] if failures else hint)
        except (KeyError, TypeError, ValueError) as exc:
            self._pause_auto()
            self._controls()
            self._fail(exc)

    def _lens(self):
        samples = self.samples
        labels = {key: [i for i, row in enumerate(self.lens_series.records, 1) if key in row] for key in samples}
        try:
            self._board_snapshot()
            if not samples:
                raise ValueError("请采集不同位置与倾角的板面")
        except ValueError as exc:
            return self._fail(exc)
        observed = self.lens_series.profiles

        def ready(results):
            self._use_lens(
                {k: item[0] for k, item in results.items()},
                observed,
                {k: item[1] for k, item in results.items()},
                from_board=True,
            )
            self._set_proposal(None)
            if self.waiting_for_lens:
                self.show_method(self.waiting_for_lens)
                self.waiting_for_lens = None
            attention = [
                f"{camera_name(k)}　{lens_summary(v[1])}" for k, v in results.items()
                if v[1]["crosscheck"].get("review_views") or v[1]["crosscheck"]["unavailable"]
            ]
            self.message.setText(attention[0] if attention else
                                 "内参已就绪　" + "　".join(
                                     f"{camera_name(k)} · {v[1]['rms_px']:.2f} px" for k, v in results.items()))

        def solve():
            results = {}
            for key, views in samples.items():
                try:
                    results[key] = fit_intrinsics(observed[key]["size"], views, view_ids=labels[key])
                except ValueError as exc:
                    raise ValueError(f"{camera_name(key)}　{exc}") from exc
            return results

        self._solve(solve, ready)

    def _board(self):
        try:
            target, _, observed = self._board_snapshot()
            if not self._common or self.origin_index is None or not self.space_series.records:
                raise ValueError("请选择共同板位并设为原点")
        except ValueError as exc:
            return self._fail(exc)
        captures, cameras = self.space_series.records.copy(), self.intrinsics
        anchor = self.origin_index
        flat = self.flat.isChecked()
        measured = self.measured.isChecked()

        def ready(result):
            fitted, quality = result
            quality.update(target=asdict(target), intrinsics=self.lens_quality, origin=anchor + 1,
                           axes="board_x_right_y_up", arrival_s=self.space_series.times)
            self._set_proposal(candidate(fitted, observed, "标定板", quality,
                                         scale=measured, vertical=flat, floor=flat))

        self._solve(lambda: fit_board(cameras, captures, origin=anchor), ready)

    def _to_joint(self):
        if not self.measured.isChecked():
            return self._fail("联合求解需实测板面尺寸，请先核对边长")
        self.show_method("scene")
        self.joint.setChecked(True)

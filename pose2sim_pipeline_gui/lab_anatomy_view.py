"""Optional layer controls for the existing MotionLab OpenSim replay."""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QDialog, QListWidget, QListWidgetItem, QVBoxLayout

from .lab_anatomy import TRACK_GROUPS, available
from .lab_atlas import ATLAS, register, tracks_for
from .lab_canvas import muscle_style, CurveLegend
from .lab_layers import LayerOverlay
from .lab_muscle_colors import MuscleColors
from .lab_replay import anatomy_tracks, model_identity, stamp
from .lab_ui import box, btn, combo, edit, label


def build_skin(path, stop, source, times, tracks=None):
    if not ATLAS.is_file():
        raise FileNotFoundError("未找到解剖图谱。")
    if tracks is None:
        tracks = anatomy_tracks(path, stop, source, times)
    elif (not source or model_identity(path) != source or not np.array_equal(tracks["times"], times)
          or ("anatomy_source" in tracks and tuple(tracks["anatomy_source"][1:]) != source)):
        raise ValueError("模型或运动文件有更新，请重新打开报告。")
    skin = register(tracks, stop)
    if skin is None or stop.is_set():
        raise ValueError("当前模型没有匹配的肌肉图层。")
    return skin, MuscleColors(skin)


class MuscleChooser(QDialog):
    """Keep a draft independent of both the anatomical layer filter and the displayed plot."""

    def __init__(self, parent, units, selected=(), *, allow_empty=False):
        super().__init__(parent)
        self.allow_empty = allow_empty
        self.resize(575, 540)
        self.setWindowTitle("选择肌长曲线")
        self.search = edit("", "搜索肌肉、分束、椎节或英文名称")
        self.search.setClearButtonEnabled(True)
        self.region = combo([("全身", "")] + [(r, r) for r in dict.fromkeys(u.region for u in units)])
        self.region.setFixedWidth(100)
        self.list = QListWidget()
        self.list.setStyleSheet("QListWidget::item {padding:4px}")
        self.items = {}
        self.units = {u.key: u for u in units}
        self.keys = [u.key for u in selected]
        for unit in sorted(units, key=lambda u: (u.group, u.label[1:], u.side)):
            item = QListWidgetItem(unit.label)
            item.setToolTip(unit.key)
            item.setData(Qt.UserRole, unit.key)
            item.setCheckState(Qt.Checked if unit.key in self.keys else Qt.Unchecked)
            self.items[unit.key] = item
            self.list.addItem(item)
        self.apply = btn("应用", self.accept, primary=True)
        self.count = label("", "muted")
        self.chosen = label("", "status", True)
        bar = box(self.count, btn("清空", self.clear, kind="flat"), None, btn("取消", self.reject), self.apply)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.addWidget(box(self.region, (self.search, 1)))
        layout.addWidget(self.chosen)
        layout.addWidget(self.list, 1)
        layout.addWidget(bar)
        self.region.currentIndexChanged.connect(self.filter)
        self.search.textChanged.connect(self.filter)
        self.list.itemChanged.connect(self.change)
        self.refresh()

    def change(self, item):
        key = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self.keys.append(key)
        else:
            self.keys.remove(key)
        self.refresh()

    def clear(self):
        for key in self.keys.copy():
            self.items[key].setCheckState(Qt.Unchecked)

    def filter(self):
        q, r = self.search.text().strip().casefold(), self.region.currentData()
        for k, item in self.items.items():
            u = self.units[k]
            item.setHidden(bool(r and r != u.region) or q not in (u.label + k).casefold())

    def refresh(self):
        n = len(self.keys)
        self.count.setText(f"已选 {n} 条")
        names = [self.units[k].label for k in self.keys]
        self.chosen.setText("　".join(names[:3]) + (" …" if n > 3 else ""))
        self.chosen.setToolTip("\n".join(names))
        self.chosen.setVisible(bool(n))
        self.apply.setEnabled(n > 0 or self.allow_empty)


class AnatomyView:
    def __init__(self, studio):
        self.studio = studio
        self.overlay = LayerOverlay(studio.deck.main)
        self.overlay.insetsChanged.connect(studio.bones.set_insets)
        self.picker = self.overlay.picker
        self.job = self.skin = self.colors = None
        self.curves = ()
        self.last = None
        self.title = label("肌长", "status")
        self.title.setToolTip("OpenSim 肌肉肌腱单元路径长度")
        self.legend = CurveLegend()
        self.unit = combo([("长度 mm", "natural"), ("相对中立位 %", "neutral")])
        self.unit.setFixedWidth(127)
        self.unit.setStyleSheet("QComboBox {min-height:20px;font-size:12px;padding:2px 5px}")
        self.unit.currentIndexChanged.connect(studio.replot)
        self.choose = btn("选择肌长", self.compare, "tune", kind="flat")
        self.overlay.openRequested.connect(self.load)
        self.picker.changed.connect(self.configure)
        studio.bones.muscle_picked.connect(self.pick)
        self.clear()

    def clear(self):
        if self.job:
            self.job[1].set()
            self.job[0].cancel()
            self.job = None
        self.skin = self.colors = None
        self.overlay.set_loading(False)
        self.overlay.hide()
        with QSignalBlocker(self.picker):
            self.picker.bind(None)
        self.studio.bones.layers(None)
        self.curves = ()
        self.last = None
        self.want_compare = False
        self.on_ready = None

    def load(self, compare=False, *, on_ready=None, tracks=None):
        s = self.studio
        if s.record is None or s.model is None:
            return
        self.want_compare = compare
        self.on_ready = on_ready
        if self.job:
            return
        if self.skin is not None:
            self._loaded()
            return
        self.overlay.set_loading(True)
        stop = threading.Event()
        path = Path(s.source.currentData())
        self.job = (s.pool.submit(build_skin, path, stop, s.model["source"], s.record.times, tracks),
                    stop, stamp(ATLAS))

    def _loaded(self):
        callback, self.on_ready = self.on_ready, None
        if callback:
            callback()
        elif self.want_compare:
            self.compare()
        else:
            self.overlay.open_panel()

    def show_track(self, key, mode):
        unit = next((u for u in self.units if u.key == key), None)
        if unit is None:
            self.studio.host.message("当前模型没有这条肌长曲线。")
            return
        self.overlay.close_panel()
        self.follow(False)
        atlas = self.skin.atlas
        for mesh, name, side in zip(*(atlas[k] for k in ("keys", "names_en", "sides"))):
            if (TRACK_GROUPS.get(name), side) == (unit.group, unit.side):
                self.picker.pick(str(mesh))
                break
        self.curves = (unit,)
        self.unit.setCurrentIndex(self.unit.findData(mode))
        self.studio.show_muscles(True)

    def poll(self):
        if not self.job or not self.job[0].done():
            return
        future, _, version = self.job
        self.job = None
        self.overlay.set_loading(False)
        try:
            skin, colors = future.result()
            if version != stamp(ATLAS):
                raise ValueError("图谱已更新，请重新打开肌肉图层。")
        except Exception as exc:
            self.on_ready = None
            self.studio.host.message(str(exc))
            self.studio.show_muscles(False)
            return
        self.skin, self.colors = skin, colors
        self.units = available(skin.tracks)
        groups = {(u.group, u.side) for u in self.units}
        tracked = {k for k, name, side in zip(*(skin.atlas[c] for c in ("keys", "names_en", "sides")))
                   if (TRACK_GROUPS.get(name), side) in groups}
        with QSignalBlocker(self.picker):
            self.picker.bind(skin.atlas, track_keys=tracked)
        self.configure()
        if not self.studio.isVisible():
            self.want_compare = False
            self.studio.show_muscles(False)
            return
        self._loaded()

    def pick(self, key):
        self.picker.pick(key)
        if key:
            self.overlay.open_panel()

    def compare(self):
        if self.skin is None:
            self.load(compare=True)
            return
        self.overlay.close_panel()
        dialog = MuscleChooser(self.studio, self.units, self.curves)
        if dialog.exec():
            self.curves = tuple(dialog.units[k] for k in dialog.keys)
            self.follow(False)
            self.studio.show_muscles(True)
        elif not self.curves:
            self.studio.show_muscles(False)
        dialog.deleteLater()

    def follow(self, enabled):
        with QSignalBlocker(self.picker):
            self.picker.switches["curves"].setChecked(enabled)
        self.last = (self.picker.focus, enabled)

    def configure(self):
        if self.skin is None:
            return
        s, p = self.studio, self.picker
        key = p.focus if p.focus in p.selected else ""
        tracks = tracks_for(self.skin.tracks, key) if key else ()
        s.bones.layers(self.skin, p, tuple(t.key for t in tracks) if p.paths else (), self.colors)
        if self.last != (key, p.curves):
            following = self.last and self.last[1]
            self.last = (key, p.curves)
            if p.curves and tracks:
                self.curves = tracks
                self.choose.setToolTip(f"共 {len(tracks)} 条路径，可选择其中任意曲线或跨部位比较")
                s.show_muscles(True)
            elif following:
                s.show_muscles(False)
        s.replot()

    def plot(self, start, end):
        s = self.studio
        graph = s.muscle_graph
        mode = self.unit.currentData()
        styles = tuple(muscle_style(i) for i in range(len(self.curves)))
        groups = {u.label.split(" · ")[0] for u in self.curves}
        single = len(groups) == 1
        self.title.setText(next(iter(groups)) if single and len(self.curves)>1 else "肌长")
        labels, lines = [], []
        times = s.record.times
        stops = np.flatnonzero(np.diff(times) > np.median(np.diff(times))*2)+1 if len(times)>1 else []
        for unit in self.curves:
            values = self.colors.series(unit.key, mode)
            name = unit.label.split(" · ")[-1] if single and len(self.curves) > 1 and " · " in unit.label else unit.label
            value = values[s.index]
            reading = "—"
            if np.isfinite(value):
                reading = (f"{value:+.1f}" if abs(value)>=.05 else "0.0") if mode == "neutral" else f"{value:.1f}"
            labels.append((name, reading))
            path = list(zip(times[start:end], values[start:end]))
            for i in reversed(stops):
                if start < i < end:
                    path.insert(i-start, (times[i], None))
            lines.append(path)
        self.legend.set_entries(labels, styles)
        graph.styles = styles
        graph.samples, graph.overlays = lines[0], lines[1:]
        graph.include_zero = mode == "neutral"
        graph.update()

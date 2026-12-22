"""Optional layer controls for the existing MotionLab OpenSim replay."""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from PySide6.QtCore import QSignalBlocker

from .lab_anatomy import TRACK_GROUPS, available
from .lab_atlas import ATLAS, register, tracks_for
from .lab_canvas import muscle_style, CurveLegend
from .lab_layers import LayerOverlay
from .lab_muscle_colors import MuscleColors, velocity_intervals
from .lab_replay import anatomy_tracks, model_identity, stamp
from .lab_ui import btn, combo, label
from .lab_metric_dialog import muscle_label


def build_skin(path, stop, source, times, tracks=None, *, rig=None):
    if not ATLAS.is_file():
        raise FileNotFoundError("未找到解剖图谱。")
    if tracks is None:
        tracks = anatomy_tracks(path, stop, source, times)
    elif (not source or model_identity(path) != source or not np.array_equal(tracks["times"], times)
          or ("anatomy_source" in tracks and tuple(tracks["anatomy_source"][1:]) != source)):
        raise ValueError("模型或运动文件有更新，请重新打开报告。")
    if rig is not None and (rig.get("source", source) != source or not np.array_equal(rig["times"], times)):
        raise ValueError("骨骼与当前运动记录不匹配，请重新载入运动。")
    skin = register(tracks, stop, defer=True, rig=rig)
    if skin is None or stop.is_set():
        raise ValueError("当前模型没有匹配的肌肉图层。")
    if skin.controls is not None:
        skin.controls.precompute(skin, path, source, stop)
    if stop.is_set() or model_identity(path) != source:
        raise ValueError("模型或运动文件有更新，请重新打开报告。")
    from .lab_material import material_coordinates
    from .lab_surface_motion import display_lengths
    colors = MuscleColors(skin, display=display_lengths(skin.tracks, skin.atlas))
    colors.material = material_coordinates(skin)
    return skin, colors


class AnatomyView:
    def __init__(self, studio):
        self.studio = studio
        self.overlay = LayerOverlay(studio.deck.main)
        self.overlay.insetsChanged.connect(studio.bones.set_insets)
        self.picker = self.overlay.picker
        self.job = self.skin = self.colors = None
        self.curves = ()
        self.last = None
        self.title = label("肌肉长度", "status")
        self.title.setToolTip("OpenSim 肌肉肌腱单元路径长度")
        self.legend = CurveLegend()
        self.unit = combo([("长度 mm", "natural"), ("相对中立位 %", "neutral"), ("伸缩速度 mm/s", "rate")])
        self.unit.setFixedWidth(127)
        self.unit.setStyleSheet("QComboBox {min-height:20px;font-size:12px;padding:2px 5px}")
        self.unit.currentIndexChanged.connect(studio.replot)
        self.choose = btn("选择指标", self.compare, "tune", kind="flat")
        self.overlay.openRequested.connect(self.load)
        self.overlay.learn.toggled.connect(self.study)
        studio.study.finished.connect(lambda: self.overlay.learn.setChecked(False))
        studio.study.picked.connect(self.pick)
        self.overlay.panelOpened.connect(self.reveal)
        self.picker.changed.connect(self.configure)
        studio.bones.muscle_picked.connect(self.pick)
        self.clear()

    def clear(self):
        if self.job:
            self.job[1].set()
            self.job[0].cancel()
            self.job = None
        self.skin = self.colors = None
        self.units = ()
        self.background = False
        self.overlay.set_loading(False)
        self.overlay.hide()
        self.overlay.learn.setChecked(False)
        self.studio.study.bind(None)
        self.on_error = None
        self.quiet_load = False
        with QSignalBlocker(self.picker):
            self.picker.bind(None)
        self.studio.bones.layers(None)
        self.curves = ()
        self.last = None
        self.want_compare = False
        self.on_ready = None

    def load(self, compare=False, *, on_ready=None, on_error=None, tracks=None, background=False):
        s = self.studio
        if s.record is None or s.model is None:
            return
        self.background = background
        self.want_compare = compare
        self.on_ready = on_ready
        self.on_error = on_error
        if self.job:
            return
        if self.skin is not None:
            self._loaded()
            return
        self.overlay.set_loading(True)
        stop = threading.Event()
        path = Path(s.source.currentData())
        self.job = (s.pool.submit(build_skin, path, stop, s.model["source"], s.record.times, tracks, rig=s.model),
                    stop, stamp(ATLAS))

    def _loaded(self):
        callback, self.on_ready = self.on_ready, None
        self.on_error = None
        if not self.background:
            self.reveal()
        if callback:
            callback()
        elif self.background:
            return
        elif self.want_compare:
            self.compare()
        else:
            self.overlay.open_panel()

    def show_track(self, key, mode):
        unit = next((u for u in self.units if u.key == key), None)
        if unit is None:
            self.studio.host.message("当前模型没有这条肌肉长度曲线。")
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
            self.overlay.learn.setChecked(False)
            error, self.on_error = self.on_error, None
            if error:
                error(str(exc))
            else:
                self.studio.host.message(str(exc))
            self.studio.show_muscles(False)
            return
        self.skin, self.colors = skin, colors
        self.studio.study.bind(skin.atlas)
        self.quiet_load = self.background
        self.units = available(skin.tracks)
        groups = {(u.group, u.side) for u in self.units}
        tracked = {k for k, name, side in zip(*(skin.atlas[c] for c in ("keys", "names_en", "sides")))
                   if (TRACK_GROUPS.get(name), side) in groups}
        with QSignalBlocker(self.picker):
            self.picker.bind(skin.atlas, track_keys=tracked)
            if self.background:
                self.picker.switches["muscles"].setChecked(False)
        self.configure()
        if not self.studio.isVisible():
            self.want_compare = False
            self.studio.show_muscles(False)
            return
        self._loaded()

    def reveal(self):
        if self.quiet_load:
            self.quiet_load = False
            self.picker.switches["muscles"].setChecked(True)

    def study(self, enabled):
        s = self.studio
        self.overlay.close_panel()
        if not enabled:
            s.sidebar.setCurrentWidget(s.observer)
            if self.skin is not None:
                self.last = (self.picker.focus, self.picker.curves)
                s.replot()
        elif self.skin is None:
            self.load(on_ready=lambda: self.study(self.overlay.learn.isChecked()))
        else:
            self.reveal()
            self.picker.switches["muscles"].setChecked(True)
            self.picker.switches["bellies"].setChecked(True)
            s.sidebar.setCurrentWidget(s.study)
            s.study.show_key(self.picker.focus)

    def pick(self, key):
        self.picker.pick(key)
        if key and not self.overlay.learn.isChecked():
            self.overlay.open_panel()

    def compare(self):
        if self.skin is None:
            self.load(compare=True)
            return
        self.overlay.close_panel()
        if not self.studio.select_metrics(chart=1) and not self.curves:
            self.studio.show_muscles(False)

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
        self.colors.shoulder_active = s.bones.shoulder_active
        s.bones.layers(self.skin, p, tuple(t.key for t in tracks) if p.paths else (), self.colors)
        if self.overlay.learn.isChecked():
            s.study.show_key(key)
            return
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
        self.title.setText(next(iter(groups)) if single and len(self.curves)>1 else "肌肉长度")
        labels, lines = [], []
        times = s.record.times
        dt = np.diff(times)
        if mode == "rate":
            stops = np.flatnonzero(~velocity_intervals(dt)) + 1
        else:
            stops = np.flatnonzero(dt > np.median(dt) * 2) + 1 if dt.size else []
        for unit in self.curves:
            values = self.colors.series(unit.key, mode)
            name = unit.label.split(" · ")[-1] if single and len(self.curves) > 1 and " · " in unit.label else muscle_label(unit.label)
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
        graph.include_zero = mode != "natural"
        graph.update()

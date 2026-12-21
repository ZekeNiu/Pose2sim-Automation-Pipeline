"""Replay readouts. The watch list and the visible plots have independent lifetimes."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QDialog, QGridLayout, QMenu, QSizePolicy, QVBoxLayout

from .lab_anatomy_view import MuscleChooser
from .lab_observer import _field_button
from .lab_ui import box, btn, check, col, label

SIDES = ("左侧", "右侧", "总力")
DIRECTIONS = ("内外侧 X", "垂直 Y", "前后 Z")


class ForceChooser(QDialog):
    def __init__(self, parent, selected):
        super().__init__(parent)
        self.setWindowTitle("选择受力指标")
        self.buttons = {}
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setSpacing(16)
        for row, axis in enumerate((1, 0, 2)):
            grid.addWidget(label(DIRECTIONS[axis], "status"), row, 0)
            for side, title in enumerate(SIDES):
                key = (axis, side)
                button = check(title, key in selected)
                button.setAccessibleName(title + DIRECTIONS[axis])
                self.buttons[key] = button
                grid.addWidget(button, row, side + 1)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.addLayout(grid)
        layout.addSpacing(14)
        layout.addWidget(box(None, btn("取消", self.reject), btn("应用", self.accept, primary=True)))


class Watch:
    def __init__(self, studio):
        self.studio = studio
        self.panel = studio.observer
        self.panel.add_menu = self.menu
        self.panel.choose_btn.setToolTip("选择运动学、肌长和受力指标")
        self.buttons = {}
        self.muscles = ()
        self.forces = ()

    def menu(self):
        s = self.studio
        s.pause_playback()
        button = self.panel.choose_btn
        menu = QMenu(button)
        menu.addAction("运动学　角度、速度与位移", self.panel.choose).setEnabled(bool(self.panel._catalog))
        if s.model is not None:
            menu.addAction("肌长　长度与相对中立位变化", lambda: s.anatomy.load(on_ready=self.choose_muscles))
        if s.force_plot.data is not None:
            menu.addAction("受力　分侧与总力", self.choose_force)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(button.mapToGlobal(button.rect().bottomLeft()))

    def choose_muscles(self):
        dialog = MuscleChooser(self.panel, self.studio.anatomy.units, self.muscles, allow_empty=True)
        dialog.setWindowTitle("选择肌长指标")
        if dialog.exec():
            self.muscles = tuple(dialog.units[k] for k in dialog.keys)
            self.rebuild()
        dialog.deleteLater()

    def choose_force(self):
        dialog = ForceChooser(self.panel, self.forces)
        if dialog.exec():
            self.forces = tuple(k for k, b in dialog.buttons.items() if b.isChecked())
            self.rebuild()
        dialog.deleteLater()

    def reset(self, *, force_only=False):
        if not self.forces and (force_only or not self.muscles):
            return
        if not force_only:
            self.muscles = ()
        self.forces = ()
        self.rebuild()

    def remove(self, key):
        self.muscles = tuple(u for u in self.muscles if u.key != key)
        self.forces = tuple(k for k in self.forces if k != key)
        self.rebuild()

    def rebuild(self):
        o = self.panel
        layout = o.extras.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.buttons.clear()
        for group, entries, units in (
            ("肌长", [(u.key, u.label) for u in self.muscles], ("mm", "%")),
            ("受力", [(k, f"{SIDES[k[1]]} · {DIRECTIONS[k[0]]}") for k in self.forces], ("N", "N/kg")),
        ):
            if entries:
                layout.addWidget(label(group, "muted"))
            for key, title in entries:
                name = label(title, "status")
                name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
                name.setToolTip(title)
                remove = btn("×", lambda k=key: self.remove(k), kind="flat")
                remove.setFixedSize(24, 23)
                remove.setAccessibleName("移除" + title)
                cells = []
                for unit in units:
                    pair = (key, unit)
                    button = _field_button(title + " " + unit, lambda k=pair: self.focus(k))
                    if unit == "%":
                        button.setToolTip("相对中立位变化")
                    self.buttons[pair] = button, title
                    cells.append((button, 1))
                layout.addWidget(col(box((name, 1), remove, gap=2), box(*cells, gap=5), gap=2))
        active = o.extra_focus
        o.extras.setVisible(bool(self.buttons))
        o._set_selection(o.selected, o.field, notify=False)
        if self.buttons:
            self.focus(active if active in self.buttons else next(iter(self.buttons)))
        elif not o.selected and o._catalog:
            o._set_selection([next(iter(o._catalog))], "")
        else:
            self.studio.replot()

    def focus(self, pair):
        o = self.panel
        o.extra_focus = pair
        for button, _ in o._buttons.values():
            button.setChecked(False)
        active, name = self.buttons[pair]
        o.name.setText(name)
        o.name.setToolTip(name)
        o.unit_label.setText(pair[1])
        o.scroll.ensureWidgetVisible(active.parentWidget().parentWidget(), 0, 3)
        if pair == next(iter(self.buttons)):
            o.scroll.verticalScrollBar().setValue(0)
        self.studio.replot()

    def update(self):
        if not self.buttons:
            return
        o, s = self.panel, self.studio
        if not o.selected and o.extra_focus is None:
            o.extra_focus = next(iter(self.buttons))
            title = self.buttons[o.extra_focus][1]
            o.name.setText(title)
            o.name.setToolTip(title)
            o.unit_label.setText(o.extra_focus[1])
        data = s.force_plot.data
        sample = s.force_plot.trace.marker_time
        i = data.index_at(sample, linked=True) if self.forces and data is not None and sample is not None else None
        force = {unit: data.values(unit)[i] for unit in ("N", "N/kg")} if i is not None else {}
        for pair, (button, _) in self.buttons.items():
            key, unit = pair
            if isinstance(key, str):
                mode = "natural" if unit == "mm" else "neutral"
                value = s.anatomy.colors.series(key, mode)[s.index]
            elif i is not None:
                axis, side = key
                row = force[unit]
                value = row[axis] + row[axis+3] if side == 2 else row[axis + 3*side]
            else:
                value = math.nan
            text = "—"
            if math.isfinite(value):
                text = f"{value:.3f}" if unit == "N/kg" else f"{value:.1f}"
            button.setText(text + " " + unit)
            button.setChecked(pair == o.extra_focus)
            if pair == o.extra_focus:
                o.value.setText(text)

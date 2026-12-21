"""Replay readouts. The watch list and the visible plots have independent lifetimes."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QSizePolicy

from .lab_metric_dialog import DIRECTIONS, SIDES, KIN, LENGTH, muscle_label
from .lab_observer import _field_button
from .lab_ui import box, btn, col, label


class Watch:
    def __init__(self, studio):
        self.studio = studio
        self.panel = studio.observer
        self.panel.add_menu = self.menu
        self.panel.choose_btn.setToolTip("选择运动学、肌肉长度和受力指标")
        self.order = []
        self.buttons = {}
        self.muscles = ()
        self.forces = ()

    def menu(self):
        self.studio.select_metrics()

    def reset(self, *, force_only=False):
        if not self.forces and (force_only or not self.muscles):
            return
        if not force_only:
            self.muscles = ()
            self.order = []
        self.forces = ()
        self.rebuild()

    def remove(self, key):
        self.muscles = tuple(u for u in self.muscles if u.key != key)
        self.forces = tuple(k for k in self.forces if k != key)
        self.rebuild()

    def rebuild(self, *, first=None):
        o = self.panel
        layout = o.extras.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.buttons.clear()
        for group, entries, units in (
            ("肌肉长度", [(u.key, muscle_label(u.label)) for u in self.muscles], ("mm", "%", "mm/s")),
            ("受力", [(k, f"{SIDES[k[1]]}{DIRECTIONS[k[0]]}") for k in self.forces], ("N", "N/kg")),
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
        if first and first[0] == KIN:
            self.studio.replot()
        elif first:
            self.focus((first[1], "mm" if first[0] == LENGTH else "N"))
        elif self.buttons:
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
                mode = {"mm": "natural", "%": "neutral", "mm/s": "rate"}[unit]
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

"""Multi-select observation panel shared by live, TRC and OpenSim sources."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .lab_metrics import GROUPS, anatomical_order, mot_series, point_catalog
from .lab_ui import box, btn, check, col, combo, edit, help_btn, label, line, scroll


def _formatted(value, unit):
    if value is None or not math.isfinite(value):
        return "—"
    places = 1 if unit.startswith("°") else 2
    text = f"{value:.{places}f}"
    return text.lstrip("-") if text in ("-0.0", "-0.00") else text


def _description(item):
    text = item.detail
    if item.coordinate:
        text += f"\nOpenSim · {item.coordinate}"
    return text


def _field_button(title, action):
    button = btn("—", action)
    button.setAccessibleName(title)
    button.setToolTip(f"查看{title}曲线")
    button.setCheckable(True)
    button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    button.setStyleSheet("""
        QPushButton {background:#f6f6f3; border:1px solid transparent; border-radius:7px;
                     padding:4px 1px; font:600 14px 'Segoe UI'; min-height:20px}
        QPushButton:checked {background:#2b2b28; color:#fff}
        QPushButton:hover, QPushButton:focus {border-color:#898980}
    """)
    return button


class SelectionDialog(QDialog):
    """Edit a draft selection. Cancel never mutates the observer."""

    def __init__(self, parent, catalogue, selected, active):
        super().__init__(parent)
        self.setWindowTitle("选择观察指标")
        self.resize(600, 520)
        self.search = edit("", "搜索关节、动作或坐标名称")
        self.search.setClearButtonEnabled(True)
        self.groups = combo(
            [("所有部位", "")] + [(g, g) for g in GROUPS if any(m.group == g for m in catalogue)]
        )
        self.groups.setFixedWidth(128)
        self.buttons = {}
        self.sections = {}
        container = col(gap=9, margins=(2, 4, 14, 4))
        for group in GROUPS:
            members = [item for item in catalogue if item.group == group]
            if not members:
                continue
            # Place equivalent left and right measurements next to one another.
            members.sort(key=anatomical_order)
            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(6)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            for item in members:
                selector = check(item.title, item.field in selected)
                selector.setToolTip(_description(item))
                selector.setAccessibleDescription(item.detail)
                selector.toggled.connect(self.refresh_count)
                self.buttons[item.field] = selector
            grid_widget = QWidget()
            grid_widget.setLayout(grid)
            block = col(box(label(group, "heading"), (line(), 1)), grid_widget, gap=6)
            container.layout().addWidget(block)
            self.sections[group] = (block, grid, members)
        self.empty = label("没有匹配的指标", "muted")
        container.layout().addWidget(self.empty)
        container.layout().addStretch()
        area = scroll(container)
        self.confirm = btn("应用", self.accept, primary=True)
        self.confirm.setDefault(True)
        self.count = label("", "muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        layout.addWidget(box(self.groups, (self.search, 1)))
        layout.addWidget(area, 1)
        layout.addWidget(line())
        layout.addWidget(box(self.count, None, btn("取消", self.reject), self.confirm))
        self.search.textChanged.connect(self.filter_items)
        self.groups.currentIndexChanged.connect(self.filter_items)
        self.filter_items()
        self.refresh_count()
        if active in self.buttons:
            self.buttons[active].setFocus()

    def selected_fields(self):
        return [key for key, selector in self.buttons.items() if selector.isChecked()]

    def refresh_count(self):
        count = len(self.selected_fields())
        self.count.setText(f"已选 {count} 项" if count else "至少选择一项")
        self.confirm.setEnabled(bool(count))

    def filter_items(self):
        category = self.groups.currentData()
        search = self.search.text().strip().casefold()
        total = 0
        for group, (block, grid, members) in self.sections.items():
            n = 0
            for item in members:
                selector = self.buttons[item.field]
                grid.removeWidget(selector)
                text = (item.title + item.coordinate).casefold()
                visible = (not category or category == group) and search in text
                selector.setVisible(visible)
                if visible:
                    grid.addWidget(selector, n // 2, n % 2)
                    n += 1
            total += n
            block.setVisible(bool(n))
        self.empty.setVisible(total == 0)


class Observer(QWidget):
    """Publish one trend field while retaining the other selected live readouts."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(220)
        self._saved = {}
        self._source = ""
        self._pending = None
        self._selected = []
        self._lookup = {}
        self._catalog = {}
        self._values = {}
        self.field = ""
        self._buttons = {}
        self._rows = {}
        self.choose_btn = btn("多选", self.choose, "add", kind="flat")
        self.choose_btn.setToolTip("选择要同时显示的角度、角速度及空间指标")
        self.info = help_btn(self, "如何观察关节", self._help)
        self.name = label("", "status")
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.value = label("—", "metric")
        self.value.setStyleSheet("QLabel#metric {font-size:36px;letter-spacing:-1px}")
        self.unit_label = label("", "unit")
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(54)
        self.scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addWidget(box(label("观察指标", "heading"), self.info, None, self.choose_btn, gap=4))
        layout.addWidget(self.name)
        layout.addWidget(box(self.value, self.unit_label, None, gap=5))
        layout.addWidget(line())
        layout.addWidget(self.scroll, 1)
        self.use_points()

    def sizeHint(self):
        return QSize(257, 342)

    @property
    def title(self):
        item = self._lookup.get(self.field)
        if not item:
            return "暂无可用指标"
        if not item.speed:
            return item.title
        return item.title + (" · 角速度" if self.field == item.speed else " · 角度")

    @property
    def unit(self):
        item = self._lookup.get(self.field)
        return ("°/s" if self.field == item.speed else item.unit) if item else ""

    @property
    def joint(self):
        item = self._lookup.get(self.field)
        return item.joint if item else ""

    @property
    def joints(self):
        return {self._catalog[k].joint for k in self._selected if self._catalog[k].joint}

    @property
    def selected(self):
        return tuple(self._selected)

    def _help(self):
        item = self._lookup.get(self.field)
        detail = f"**{self.title}**\n\n{_description(item)}\n\n" if item else ""
        mode = (
            "OpenSim 按所选模型坐标显示角度。角速度是该坐标随秒数的变化率，正值表示坐标增加。带「约束」的量由模型约束决定。"
            if self._source == "osim"
            else "关键点角度取两段向量的夹角，范围为 0° 至 180°。角速度为正表示夹角在增大。二维画面的角度还受观察方向影响。"
            "要区分内旋、外旋等轴向运动，请在匹配的 OpenSim 模型中选择对应坐标。"
        )
        return (
            detail
            + "点「多选」添加多个观察部位。点任一数值，把它切换为下方曲线。点击骨架上的关节也可加入观察。\n\n"
            + mode
            + "\n\n空间速率为速度大小。分轴速度有正负号。缺少可用数据时显示短横线。"
        )

    def use_points(self, markers=None, *, allow_space=True):
        self._configure("points", point_catalog(markers, allow_space=allow_space))

    def use_mot(self, mot, prepared=None, *, model=None):
        catalogue, history = mot_series(mot, model) if prepared is None else prepared
        self._configure("osim", catalogue)
        return history

    def _configure(self, source, catalogue):
        if self._source and self._selected:
            self._saved[self._source] = (self._selected.copy(), self.field)
        self._source = source
        self._values = {}
        self._catalog = {m.field: m for m in catalogue}
        self._lookup = {field: m for m in catalogue for field in (m.field, m.speed) if field}
        previous, focus = self._saved.get(source, ([], ""))
        chosen = [field for field in previous if field in self._catalog]
        if not chosen:
            chosen = [m.field for m in catalogue if m.joint in {"right_knee", "left_knee"} and m.speed]
            chosen.sort(key=lambda f: self._catalog[f].joint != "right_knee")
            if not chosen:
                chosen = list(self._catalog)[:1]
        if source == "osim" and self._pending:
            coordinate, speed = self._pending
            self._pending = None
            match = next((m for m in catalogue if m.coordinate == coordinate), None)
            if match:
                if match.field not in chosen:
                    chosen.append(match.field)
                focus = match.speed if speed else match.field
        self.choose_btn.setEnabled(bool(self._catalog))
        self._set_selection(chosen, focus, notify=False)

    def _set_selection(self, chosen, focus, *, notify=True):
        self._selected = list(dict.fromkeys(chosen))
        if focus not in self._lookup or self._lookup[focus].field not in self._selected:
            first = self._catalog[self._selected[0]] if self._selected else None
            focus = (first.speed or first.field) if first else ""
        self.field = focus
        self._buttons.clear()
        self._rows.clear()
        container = col(gap=5, margins=(0, 2, 6, 0))
        container.setObjectName("paper")
        for angular in (True, False):
            section = [
                self._catalog[key] for key in self._selected if bool(self._catalog[key].speed) == angular
            ]
            if not section:
                continue
            if not angular:
                container.layout().addWidget(label("空间运动", "muted"))
            for item in section:
                row = self._row(item)
                self._rows[item.field] = row
                container.layout().addWidget(row)
        container.layout().addStretch()
        old = self.scroll.takeWidget()
        if old:
            old.hide()
            old.deleteLater()
        self.scroll.setWidget(container)
        self._focus(focus, notify=notify)

    def _row(self, item):
        name = label(item.label, "status")
        name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        name.setToolTip(_description(item))
        remove = btn("×", lambda: self._remove(item.field), kind="flat")
        remove.setFixedSize(24, 23)
        remove.setToolTip(f"移除{item.title}")
        remove.setAccessibleName(remove.toolTip())
        remove.setVisible(len(self._selected) > 1)
        head = box((name, 1), remove, gap=2)
        cells = []
        for field in (item.field, item.speed):
            if not field:
                continue
            unit = "°/s" if field == item.speed else item.unit
            title = item.title + ("角速度" if field == item.speed else "角度" if item.speed else "")
            button = _field_button(title, lambda key=field: self._focus(key))
            self._buttons[field] = (button, unit)
            cells.append((button, 1))
        return col(head, box(*cells, gap=5), gap=2)

    def _focus(self, field, *, notify=True):
        self.field = field
        self.name.setText(self.title)
        self.name.setToolTip(self.title)
        self.unit_label.setText(self.unit)
        for key, (button, _) in self._buttons.items():
            button.setChecked(key == field)
        self.update_values(self._values)
        if field in self._lookup:
            row = self._rows[self._lookup[field].field]
            self.scroll.ensureWidgetVisible(row, 0, 3)
        if notify:
            self.changed.emit()

    def _remove(self, field):
        if len(self._selected) > 1:
            self._set_selection([k for k in self._selected if k != field], self.field)

    def choose(self):
        if not self._catalog:
            return
        active = self._lookup[self.field].field
        dialog = SelectionDialog(self, list(self._catalog.values()), self._selected, active)
        if dialog.exec():
            fields = dialog.selected_fields()
            if fields:
                previous = [k for k in self._selected if k in fields]
                self._set_selection(previous + [k for k in fields if k not in previous], self.field)
        dialog.deleteLater()

    def _select(self, item, speed):
        field = item.speed if item.speed and speed else item.field
        if item.field in self._selected:
            self._focus(field)
        else:
            self._set_selection([*self._selected, item.field], field)

    def pick(self, joint):
        options = [m for m in self._catalog.values() if m.joint == joint]
        if not options:
            return False
        current = self._lookup.get(self.field)
        speed = current is None or not current.speed or self.field == current.speed
        item = next((m for m in options if m.field in self._selected), options[0])
        self._select(item, speed)
        return True

    def select_coordinate(self, coordinate, speed=False):
        item = next((m for m in self._catalog.values() if coordinate and m.coordinate == coordinate), None)
        if item is None:
            self._pending = (coordinate, speed)
            return False
        self._pending = None
        self._select(item, speed)
        return True

    def update_values(self, metrics):
        self._values = metrics if metrics is not None else {}
        self.value.setText(_formatted(self._values.get(self.field), self.unit))
        for key, (button, unit) in self._buttons.items():
            button.setText(f"{_formatted(self._values.get(key), unit)} {unit}")

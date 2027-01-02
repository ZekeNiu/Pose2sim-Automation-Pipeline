"""Multi-select observation panel shared by live, TRC and OpenSim sources."""

from __future__ import annotations

import math

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .lab_canvas import curve_icon, curve_style, fit_curve_name
from .lab_metrics import GROUPS, anatomical_order, mot_series, point_catalog
from .lab_ui import box, btn, check, col, combo, edit, help_btn, label, line, scroll

UNIT_NAMES = {"°": "角度", "°/s": "角速度", "m/s": "线速度", "m": "位移"}


def _field_for_unit(item, unit):
    if unit == item.unit:
        return item.field
    return item.speed if unit == "°/s" else None


def _comparison_units(catalogue):
    return [unit for unit in UNIT_NAMES if sum(bool(_field_for_unit(m, unit)) for m in catalogue) >= 2]


def _formatted(value, unit):
    if value is None or not math.isfinite(value):
        return "—"
    places = 1 if unit.startswith("°") else 2
    text = f"{value:.{places}f}"
    return text.lstrip("-") if text in ("-0.0", "-0.00") else text


def metric_label(item):
    base, sep, movement = item.title.partition(" · ")
    if sep and base[-1:] in ("肩", "肘", "腕", "髋", "膝", "踝") and item.speed:
        base += "关节"
    if sep and base.endswith(("距下", "跖趾")):
        base += "关节"
    if movement in ("躯干与大腿", "小腿与足轴", "前臂与手掌"):
        movement += "夹角"
    text = base + movement.replace(" / ", "与").replace(" · ", " ")
    return text + ("（约束）" if item.constrained else "")


def _description(item):
    text = item.detail
    if item.coordinate:
        text += f"\nOpenSim 坐标  {item.coordinate}"
    return text


def _field_button(title, action):
    button = btn("—", action)
    button.setAccessibleName(title)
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

    def __init__(self, parent, catalogue, selected, active, *, compare_unit=None):
        super().__init__(parent)
        self.comparing = compare_unit is not None
        self.setWindowTitle("选择指标" if self.comparing else "选择观察指标")
        self.resize(660 if self.comparing else 600, 520)
        self.search = edit("", "搜索关节、动作或坐标名称")
        self.search.setClearButtonEnabled(True)
        self._catalog = {m.field: m for m in catalogue}
        if self.comparing:
            units = _comparison_units(catalogue)
            self.groups = combo([(f"{UNIT_NAMES[u]}   {u}", u) for u in units])
            self.groups.setAccessibleName("曲线单位")
            self.groups.setFixedWidth(153)
            self.groups.setCurrentIndex(max(0, self.groups.findData(compare_unit)))
            self._order = list(selected)
        else:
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
            grid_widget = QWidget()
            grid = QGridLayout(grid_widget)
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(6)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            for item in members:
                selector = check(metric_label(item), item.field in selected)
                # filter_items toggles visibility before the first layout pass.
                # Qt shows a parentless control as its own top-level window.
                selector.setParent(grid_widget)
                selector.setToolTip(_description(item))
                selector.setAccessibleDescription(item.detail)
                if self.comparing:
                    selector.toggled.connect(lambda on, f=item.field: self.change_curve(f, on))
                else:
                    selector.toggled.connect(self.refresh_count)
                self.buttons[item.field] = selector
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
        if self.comparing:
            self.tags = []
            self.tag_bar = box(None, gap=6)
            tags = scroll(self.tag_bar)
            tags.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            tags.setFixedHeight(53)
            layout.addWidget(tags)
        layout.addWidget(area, 1)
        layout.addWidget(line())
        layout.addWidget(box(self.count, None, btn("取消", self.reject), self.confirm))
        self.search.textChanged.connect(self.filter_items)
        self.groups.currentIndexChanged.connect(self.filter_items)
        self.filter_items()
        if not self.comparing:
            self.refresh_count()
        if active in self.buttons and not self.buttons[active].isHidden():
            self.buttons[active].setFocus()

    def selected_fields(self):
        if self.comparing:
            unit = self.groups.currentData()
            return [k for k in self._order if _field_for_unit(self._catalog[k], unit)]
        return [key for key, selector in self.buttons.items() if selector.isChecked()]

    def curve_fields(self):
        unit = self.groups.currentData()
        return [_field_for_unit(self._catalog[f], unit) for f in self.selected_fields()]

    def change_curve(self, key, enabled):
        if enabled:
            self._order.append(key)
        else:
            self._order.remove(key)
        self.refresh_count()

    def refresh_count(self):
        fields = self.selected_fields()
        count = len(fields)
        if self.comparing:
            self.count.setText(f"已选 {count} 条" if count else "请选择曲线")
            self.confirm.setEnabled(count > 0)
            while len(self.tags) < count:
                i = len(self.tags)
                tag = btn("", lambda j=i: self.buttons[self.selected_fields()[j]].click())
                tag.setFixedSize(155, 29)
                tag.setIconSize(QSize(28, 15))
                self.tag_bar.layout().insertWidget(i, tag)
                self.tags.append(tag)
            for i, tag in enumerate(self.tags):
                tag.setVisible(i < count)
                if i < count:
                    item = self._catalog[fields[i]]
                    name = metric_label(item)
                    style = curve_style(item)
                    tag.setIcon(curve_icon(style))
                    tag.setStyleSheet(f"""
                    QPushButton {{color:{style.color};background:#f7f7f4;border:0;border-radius:6px;
                                  font-size:13px;text-align:left;padding:4px 7px;}}
                    QPushButton:hover,QPushButton:focus {{background:#eaeae5;}}
                """)
                    tag.setToolTip("移除" + name)
                    tag.setAccessibleName(tag.toolTip())
                    tag.setText(fit_curve_name(name, tag.fontMetrics(), 85) + "   ×")
            return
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
                match = (
                    _field_for_unit(item, category) if self.comparing else (not category or category == group)
                )
                visible = bool(match) and search in text
                if visible:
                    grid.addWidget(selector, n // 2, n % 2)
                    n += 1
                selector.setVisible(visible)
            total += n
            block.setVisible(bool(n))
        self.empty.setVisible(total == 0)
        if self.comparing:
            self.refresh_count()


class Observer(QWidget):
    """Single-value focus and optional comparison curves are independent selections."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(220)
        self._saved = {}
        self._plots = {}
        self._comparison = ()
        self._units = []
        self._source = ""
        self._pending = None
        self._selected = []
        self._lookup = {}
        self._catalog = {}
        self._values = {}
        self.field = ""
        self._buttons = {}
        self._rows = {}
        self.extras = col(gap=5)
        self.extras.hide()
        self.extra_focus = None
        self.add_menu = None
        self.choose_btn = btn("添加", self.open_selector, "add", kind="flat")
        self.choose_btn.setToolTip("选择要同时显示的角度、角速度及空间指标")
        self.info = help_btn(self, "选择观察指标", self._help)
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
            return metric_label(item)
        name = metric_label(item)
        if self.field == item.speed:
            return name.removesuffix("夹角") + "角速度"
        return name if name.endswith("角") else name + "角度"

    @property
    def unit(self):
        return self._unit(self.field) if self.field else ""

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

    @property
    def can_compare(self):
        return bool(self._units)

    @property
    def comparison(self):
        return self._comparison

    @property
    def plot_fields(self):
        return self.comparison or ((self.field,) if self.field else ())

    def _unit(self, key):
        item = self._lookup[key]
        return "°/s" if key == item.speed else item.unit

    @property
    def plot_styles(self):
        return tuple(curve_style(self._lookup[key]) for key in self.plot_fields)

    def comparison_labels(self, metrics):
        unit = self._unit(self.comparison[0])
        names = [(metric_label(self._lookup[k]), _formatted(metrics.get(k), unit)) for k in self.comparison]
        return f"{UNIT_NAMES[unit]}   {unit}", names

    def set_comparison(self, fields):
        keys = tuple(dict.fromkeys(fields))
        if keys and (
            len(keys) < 2
            or any(k not in self._lookup for k in keys)
            or len({self._unit(k) for k in keys}) != 1
        ):
            raise ValueError("请选择至少两条同一单位的可用曲线。")
        self._comparison = keys
        self._plots[self._source] = keys
        self._button_hints()
        self.changed.emit()

    def _button_hints(self):
        for button, _ in self._buttons.values():
            name = button.accessibleName()
            button.setToolTip(f"查看{name}读数，保持所选曲线" if self.comparison else f"查看{name}曲线")

    def choose_comparison(self):
        if not self.can_compare:
            return
        unit = self._unit(self.plot_fields[0]) if self.plot_fields else None
        if unit not in self._units:
            unit = self._units[0]
        chosen = [self._lookup[key].field for key in self.plot_fields if self._unit(key) == unit]
        dialog = SelectionDialog(
            self, list(self._catalog.values()), chosen, chosen[0] if chosen else "", compare_unit=unit
        )
        def apply():
            fields = dialog.curve_fields()
            if len(fields) == 1:
                self.set_comparison(())
                item = self._lookup[fields[0]]
                self._select(item, fields[0] == item.speed)
            else:
                self.set_comparison(fields)
        dialog.accepted.connect(apply)
        from .inline_panel import present_inline

        present_inline(self.parentWidget() or self, dialog)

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
            + "点「添加」选择运动学、肌肉长度和受力读数。点击读数在上方放大查看。点击骨架上的关节也可加入观察。\n\n"
            + "在「选择指标」中勾选同单位的曲线。用「叠加对比」将另一类指标放在右轴。\n\n"
            + "左侧用青绿色，右侧用橙红色，中轴与无侧别坐标用紫灰色。曲线颜色对应图例，切换顺序不会换色。\n\n"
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
        self._units = _comparison_units(catalogue)
        previous_plot = self._plots.get(source, ())
        # Never substitute channels if the new file cannot supply a full comparison.
        self._comparison = previous_plot if all(k in self._lookup for k in previous_plot) else ()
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
                self._comparison = ()
                self._plots[source] = ()
                if match.field not in chosen:
                    chosen.append(match.field)
                focus = match.speed if speed else match.field
        self.choose_btn.setEnabled(bool(self._catalog) or self.add_menu is not None)
        self._set_selection(chosen, focus, notify=False)

    def _set_selection(self, chosen, focus, *, notify=True):
        self._selected = list(dict.fromkeys(chosen))
        # The last plotted kinematic field can outlive its readout row.
        if focus not in self._lookup or (self._selected and self._lookup[focus].field not in self._selected):
            first = self._catalog[self._selected[0]] if self._selected else None
            focus = first.field if first else ""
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
        container.layout().insertWidget(0, self.extras)
        self.scroll.setWidget(container)
        self._focus(focus, notify=notify)

    def _row(self, item):
        name = label(metric_label(item), "status")
        name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        name.setToolTip(_description(item))
        remove = btn("×", lambda: self._remove(item.field), kind="flat")
        remove.setFixedSize(24, 23)
        remove.setToolTip(f"移除{metric_label(item)}")
        remove.setAccessibleName(remove.toolTip())
        head = box((name, 1), remove, gap=2)
        remove.setVisible(len(self._selected) > 1 or not self.extras.isHidden())
        cells = []
        for field in (item.field, item.speed):
            if not field:
                continue
            unit = "°/s" if field == item.speed else item.unit
            title = metric_label(item) + ("角速度" if field == item.speed else "角度" if item.speed else "")
            button = _field_button(title, lambda key=field: self._focus(key))
            self._buttons[field] = (button, unit)
            cells.append((button, 1))
        return col(head, box(*cells, gap=5), gap=2)

    def _focus(self, field, *, notify=True):
        self.extra_focus = None
        self.field = field
        self.name.setText(self.title)
        self.name.setToolTip(self.title)
        self.unit_label.setText(self.unit)
        self._button_hints()
        for key, (button, _) in self._buttons.items():
            button.setChecked(key == field)
        self.update_values(self._values)
        if field in self._lookup and self._lookup[field].field in self._rows:
            row = self._rows[self._lookup[field].field]
            self.scroll.ensureWidgetVisible(row, 0, 3)
        if notify:
            self.changed.emit()

    def _remove(self, field):
        if len(self._selected) > 1 or not self.extras.isHidden():
            self._set_selection([k for k in self._selected if k != field], self.field)

    def open_selector(self):
        if self.add_menu:
            self.add_menu()
        else:
            self.choose()

    def choose(self):
        if not self._catalog:
            return
        active = self._lookup[self.field].field if self.field in self._lookup else ""
        dialog = SelectionDialog(self, list(self._catalog.values()), self._selected, active)
        def apply():
            fields = dialog.selected_fields()
            if fields:
                previous = [k for k in self._selected if k in fields]
                self._set_selection(previous + [k for k in fields if k not in previous], self.field)
        dialog.accepted.connect(apply)
        from .inline_panel import present_inline

        present_inline(self.parentWidget() or self, dialog)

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
        speed = bool(current and current.speed and self.field == current.speed)
        item = next((m for m in options if m.field in self._selected), options[0])
        self._select(item, speed)
        return True

    def select_coordinate(self, coordinate, speed=False):
        item = next((m for m in self._catalog.values() if coordinate and coordinate in (m.coordinate, m.field)), None)
        if item is None:
            self._pending = (coordinate, speed)
            return False
        self._pending = None
        self._comparison = ()
        self._plots[self._source] = ()
        self._select(item, speed)
        return True

    def update_values(self, metrics):
        self._values = metrics if metrics is not None else {}
        if self.extra_focus is None:
            self.value.setText(_formatted(self._values.get(self.field), self.unit))
        for key, (button, unit) in self._buttons.items():
            button.setText(f"{_formatted(self._values.get(key), unit)} {unit}")

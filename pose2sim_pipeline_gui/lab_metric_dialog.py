"""Draft all readouts in one window. Each plotted axis keeps its own unit."""
from __future__ import annotations

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QDialog, QListWidget, QListWidgetItem, QVBoxLayout

from .lab_observer import UNIT_NAMES, _field_for_unit, _description, metric_label
from .lab_ui import box, btn, col, combo, edit, label, line, tabs


KIN, LENGTH, FORCE = range(3)
CATEGORIES = ("运动学", "肌肉长度", "受力")
DIRECTIONS = ("内外侧地面反作用力（X）", "垂直地面反作用力（Y）", "前后地面反作用力（Z）")
SIDES = ("左侧", "右侧", "双侧合计")


def muscle_label(name):
    group, sep, part = name.partition(" · ")
    return group + (f"（{part}）" if sep else "")


def metric_kinds(studio, *, chart=None, primary=None):
    available = (bool(studio.observer._catalog), studio.model is not None, studio.force_plot.data is not None)
    if primary is not None and not available[primary]:
        return []
    return [k for k, enabled in enumerate(available)
            if enabled and k != primary and (chart is None or k == chart)]


class MetricDialog(QDialog):
    """Only Apply modifies the view. Loading the catalogue does not open the layer panel."""

    def __init__(self, studio, *, chart=None, primary=None):
        super().__init__(studio)
        self.studio = s = studio
        self.observing = chart is None and primary is None
        self.primary = primary
        self.record = s.record
        self.force = s.force_plot.data
        self.setWindowTitle("观察指标" if self.observing else "选择指标" if primary is None else "叠加对比")
        self.resize(775, 535)
        self.setMinimumSize(610, 420)
        self.labels, self.items = {}, {}
        o, w, a, f = s.observer, s.watch, s.anatomy, s.force_plot
        self.units = {KIN: o._unit(o.plot_fields[0]) if o.plot_fields else "°",
                      LENGTH: a.unit.currentData(), FORCE: f.unit.currentData()}
        self.total = f.detail.currentData()
        if self.observing:
            current = ([(KIN, key) for key in o.selected] + [(LENGTH, u.key) for u in w.muscles]
                       + [(FORCE, key) for key in w.forces])
            self.draft = [x for x in w.order if x in current] + [x for x in current if x not in w.order]
        else:
            self.draft = ([(KIN, o._lookup[k].field) for k in o.plot_fields] +
                          [(LENGTH, u.key) for u in a.curves] + [(FORCE, axis) for axis in f.axis.keys])
        kinds = metric_kinds(s, chart=chart, primary=primary)
        self.kinds = kinds
        self.kind = (FORCE if primary is not None and FORCE in kinds else kinds[0]) if kinds else KIN
        self.categories, self.buttons = tabs([CATEGORIES[k] for k in kinds], lambda i: self.switch(kinds[i]))
        if kinds:
            self.buttons[kinds.index(self.kind)].setChecked(True)
        self.filter = combo([])
        self.filter.setFixedWidth(126)
        self.measure = combo([])
        self.measure.setFixedWidth(152)
        self.detail = combo([("左右同图", False), ("总力", True)])
        self.detail.setFixedWidth(122)
        self.detail.setCurrentIndex(int(self.total))
        self.detail.currentIndexChanged.connect(self.change_detail)
        self.query = edit("", "查找名称、部位或模型坐标")
        self.query.setClearButtonEnabled(True)
        self.list = QListWidget()
        self.chosen = QListWidget()
        for widget in (self.list, self.chosen):
            widget.setStyleSheet("QListWidget {border:1px solid #e6e6e0;border-radius:9px;background:white}"
                                 "QListWidget::item{padding:6px} QListWidget::item:selected{color:#262624;background:#eceee8}")
            widget.setUniformItemSizes(True)
            widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setAccessibleName("可选指标")
        self.chosen.setAccessibleName("已选指标，点击移除")
        self.count = label("", "status")
        self.notice = label("", "muted", True)
        self.apply = btn("应用" if primary is None else "叠加", self.accept, primary=True)
        self.apply.setDefault(True)
        self.clear = btn("清空", self.clear_selected, kind="flat")
        self.apply.setAutoDefault(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        if primary is not None:
            layout.addWidget(label(f"左轴  {CATEGORIES[primary]}　　　选择右轴指标", "heading"))
        layout.addWidget(box(self.categories, None, self.detail, self.measure, gap=8))
        self.subtitle = label("", "muted", True)
        layout.addWidget(self.subtitle)
        layout.addWidget(box((col(box(self.filter, (self.query, 1)), self.notice, (self.list, 1)), 3),
                             (col(box(self.count, None, self.clear), (self.chosen, 1)), 2), gap=15), 1)
        self.message = label("", "muted")
        layout.addWidget(line())
        layout.addWidget(box((self.message, 1), btn("取消", self.reject), self.apply))
        self.list.itemChanged.connect(self.choose)
        self.chosen.itemClicked.connect(self.remove)
        self.query.textChanged.connect(self.filter_items)
        self.filter.currentIndexChanged.connect(self.filter_items)
        self.measure.currentIndexChanged.connect(self.change_measure)
        self.pending = False
        self.finished.connect(self.detach)
        self.reload()

    def detach(self, *_):
        a = self.studio.anatomy
        if a.on_ready == self.loaded:
            a.on_ready = a.on_error = None

    def failed(self, message):
        self.pending = False
        if self.kind == LENGTH:
            self.notice.setText(message)

    def switch(self, kind):
        self.kind = kind
        self.query.clear()
        self.reload()

    def loaded(self):
        self.pending = False
        if self.kind == LENGTH:
            self.reload()

    def change_detail(self):
        self.total = self.detail.currentData()
        self.reload()

    def change_measure(self):
        self.units[self.kind] = self.measure.currentData()
        self.reload()

    def entries(self, kind):
        if kind == KIN:
            for item in self.studio.observer._catalog.values():
                if self.observing or _field_for_unit(item, self.units[KIN]):
                    yield item.field, metric_label(item), item.group, _description(item)
        if kind == LENGTH:
            for unit in sorted(getattr(self.studio.anatomy, "units", ()), key=lambda u: (u.group, u.label[1:], u.side)):
                yield unit.key, muscle_label(unit.label), unit.region, unit.key
        if kind == FORCE:
            for axis in (1, 0, 2):
                if self.observing:
                    for side, name in enumerate(SIDES):
                        yield (axis, side), f"{name}{DIRECTIONS[axis]}", name, "地面反作用力"
                else:
                    prefix = "总力" if self.total else "左右侧"
                    yield axis, f"{DIRECTIONS[axis]}  {prefix}", "", "地面反作用力"

    def reload(self):
        kind = self.kind
        a = self.studio.anatomy
        self.subtitle.setText((
            "按部位选择关节角度、角速度和空间运动指标。",
            "按部位和肌肉分束查看肌肉长度、相对中立位的变化或伸缩速度。",
            "查看左右脚各方向的地面反作用力或双侧合计值，支持按体重归一化。",
        )[kind])
        self.measure.setVisible(not self.observing)
        self.detail.setVisible(not self.observing and kind == FORCE)
        if kind == KIN:
            options = [(f"{v}   {k}", k) for k,v in UNIT_NAMES.items()
                       if any(_field_for_unit(m, k) for m in self.studio.observer._catalog.values())]
        elif kind == LENGTH:
            options = [(a.unit.itemText(i), a.unit.itemData(i)) for i in range(a.unit.count())]
        else:
            options = [(v, v) for v in ("N", "N/kg")]
        with QSignalBlocker(self.measure):
            self.measure.clear()
            for caption, key in options:
                self.measure.addItem(caption, key)
            self.measure.setCurrentIndex(max(0, self.measure.findData(self.units[kind])))
            self.units[kind] = self.measure.currentData()
        waiting = kind == LENGTH and a.skin is None
        self.notice.setVisible(waiting)
        if waiting:
            self.notice.setText("正在载入肌肉长度…")
            if not self.pending:
                self.pending = True
                a.load(on_ready=self.loaded, on_error=self.failed, background=True)
        entries = [] if waiting else list(self.entries(kind))
        for k in self.kinds:
            for key, title, _, _ in self.entries(k):
                self.labels[k, key] = title
        with QSignalBlocker(self.filter):
            self.filter.clear()
            self.filter.addItem("全部", "")
            for group in dict.fromkeys(g for _, _, g, _ in entries if g):
                self.filter.addItem(group, group)
            self.filter.setVisible(self.filter.count() > 1)
        self.items.clear()
        with QSignalBlocker(self.list):
            self.list.clear()
            for key, title, group, detail in entries:
                row = QListWidgetItem(title)
                pair = kind, key
                row.setToolTip(detail)
                row.setData(Qt.UserRole, pair)
                row.setCheckState(Qt.Checked if pair in self.draft else Qt.Unchecked)
                self.items[pair] = row, group
                self.list.addItem(row)
        self.filter_items()
        self.refresh()

    def filter_items(self):
        q = self.query.text().strip().casefold()
        group = self.filter.currentData()
        for item, region in self.items.values():
            item.setHidden(bool(group and region != group) or q not in (item.text()+item.toolTip()).casefold())

    def choose(self, item):
        kind, key = item.data(Qt.UserRole)
        pair = kind, key
        if item.checkState() == Qt.Checked:
            if pair not in self.draft:
                self.draft.append(pair)
        elif pair in self.draft:
            self.draft.remove(pair)
        self.refresh()

    def selected(self):
        return [pair for pair in self.draft if self.observing or pair in self.items]

    def remove(self, item):
        pair = item.data(Qt.UserRole)
        self.draft.remove(pair)
        if pair in self.items:
            with QSignalBlocker(self.list):
                self.items[pair][0].setCheckState(Qt.Unchecked)
        self.refresh()

    def clear_selected(self):
        chosen = self.selected()
        self.draft = [p for p in self.draft if p not in chosen]
        with QSignalBlocker(self.list):
            for item, _ in self.items.values():
                item.setCheckState(Qt.Unchecked)
        self.refresh()

    def refresh(self):
        self.chosen.clear()
        selected = self.selected()
        for kind, key in selected:
            title = self.labels.get((kind, key), str(key))
            item = QListWidgetItem("×   " + title)
            item.setToolTip(f"移除{title}")
            item.setData(Qt.UserRole, (kind, key))
            self.chosen.addItem(item)
        self.count.setText(f"已选 {len(selected)} 项")
        self.apply.setEnabled(bool(selected))
        self.message.setText("首项作为默认读数，点击右侧条目移除" if self.observing else "点击右侧条目移除")

    def accept(self):
        if not self.selected():
            return
        if self.studio.record is not self.record or (self.force is not self.studio.force_plot.data
                and any(k == FORCE for k, _ in self.selected())):
            self.message.setText("数据已更新，请重新选择")
            self.apply.setEnabled(False)
            return
        super().accept()

    def commit(self):
        s = self.studio
        o, w, a, f = s.observer, s.watch, s.anatomy, s.force_plot
        chosen = self.selected()
        muscle = {u.key: u for u in getattr(a, "units", ())}
        if self.observing:
            w.order = chosen
            w.muscles = tuple(muscle[key] for kind, key in chosen if kind == LENGTH)
            w.forces = tuple(key for kind, key in chosen if kind == FORCE)
            fields = [key for kind, key in chosen if kind == KIN]
            o._set_selection(fields, fields[0] if fields else o.field, notify=False)
            w.rebuild(first=chosen[0])
            return
        keys = [key for _, key in chosen]
        if self.kind == KIN:
            fields = [_field_for_unit(o._catalog[key], self.units[KIN]) for key in keys]
            if len(fields) > 1:
                o.set_comparison(fields)
            else:
                o.set_comparison(())
                o._select(o._lookup[fields[0]], self.units[KIN] == "°/s")
        elif self.kind == LENGTH:
            a.curves = tuple(muscle[key] for key in keys)
            a.follow(False)
            a.unit.setCurrentIndex(a.unit.findData(self.units[LENGTH]))
        else:
            f.axis.keys = keys
            for key, button in f.axis.buttons.items():
                button.setChecked(key in keys)
            f.detail.choose(self.total)
            f.unit.choose(self.units[FORCE])
        if self.primary is not None:
            s.set_overlay(self.primary, self.kind)
        else:
            s.toggles[self.kind].setChecked(True)
            s.arrange(reopen=True)
            s.replot()

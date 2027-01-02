"""Metric catalogue and sample inspection for live monitoring and replay."""

from __future__ import annotations

import math
from bisect import bisect_left

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .inline_panel import MetricList
from .lab_canvas import Trace, pen
from .lab_ui import box, btn, combo, edit, label
from .realtime_metrics import CSV_METRICS

_PARTS = {
    "hip": "髋关节",
    "knee": "膝关节",
    "ankle": "踝关节",
    "shoulder": "肩关节",
    "elbow": "肘关节",
    "wrist": "腕关节",
    "heel": "足跟",
    "bigtoe": "大趾",
    "trunk": "躯干",
    "neck": "颈部",
    "head": "头部",
    "pelvis": "骨盆",
    "com": "全身质心",
}
_SIDE = {"left": "左侧", "right": "右侧", "difference": "左右差", "center": "不分侧"}
_QUANTITIES = ("角度", "角速度", "位置", "位移", "路径长度", "速度分量", "速率", "加速度")
_LANDMARKS = {"Hip": "hip", "Neck": "neck", "Head": "head"}
for _name in ("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle", "Heel", "BigToe"):
    for _side in ("L", "R"):
        _LANDMARKS[_side + _name] = _name.lower()


def joint_filter(point):
    """Only markers with corresponding metrics are clickable."""
    if point not in _LANDMARKS:
        return None
    return _LANDMARKS[point], {"L": "left", "R": "right"}.get(point[0], "center")


def classify(key):
    tokens = key.split("_")
    side = tokens.pop(0) if tokens[0] in ("left", "right") else ("difference" if "diff" in tokens else "center")
    if "deg" in tokens:
        quantity = "角速度" if tokens[-1] == "s" else "角度"
    elif "acc" in tokens:
        quantity = "加速度"
    elif "displacement" in tokens:
        quantity = "位移"
    elif "path" in tokens:
        quantity = "路径长度"
    elif "speed" in tokens:
        quantity = "速率"
    elif tokens[-1] == "s":
        quantity = "速度分量"
    else:
        quantity = "位置"
    return tokens[0], side, quantity


def availability(key, unit):
    if unit.startswith("px"):
        return "二维投影"
    if unit.startswith("m"):
        return (
            "尺度和竖直方向已知的多目三维"
            if any(a in key.split("_") for a in ("x", "y", "z", "vx", "vy", "vz"))
            else "有尺度的多目三维"
        )
    if "_index" in key:
        return "单目估计"
    if "_yaw_" in key:
        return "有竖直依据的多目三维"
    if "_tilt_" in key or "ankle" in key or key.startswith("neck_"):
        return "二维投影或多目三维"
    return "二维投影、单目估计或多目三维"


def applicable(key, unit, space, quality):
    """Filter by measurement prerequisites, never by a single frame's occlusion."""
    if not space:
        return True
    if unit.endswith(("/s", "/s²")) and quality.get("time_trusted") is False:
        return False
    if unit.startswith("px"):
        return space == "2d"
    if unit.startswith("m"):
        axes = {"x", "y", "z", "vx", "vy", "vz"}.intersection(key.split("_"))
        return (space == "3d" and bool(quality.get("metric_scale")) and
                (not axes or bool(quality.get("vertical"))))
    if "_index" in key:
        return space == "mono"
    if "_yaw_" in key or "_tilt_" in key:
        return (space == "2d" and "_tilt_" in key) or (space == "3d" and bool(quality.get("vertical")))
    if space == "mono" and ("ankle" in key or key.startswith("neck_")):
        return False
    return True


def _search_form(text):
    """Match short names used by earlier releases as well as full joint names."""
    return text.casefold().replace("关节", "").replace("角度变化率", "角速度").replace("角变化率", "角速度")


class _MetricRow(QStyledItemDelegate):
    """A stable name column, an aligned unit and one unambiguous check mark."""

    def sizeHint(self, option, index):
        return QSize(0, max(38, option.fontMetrics.height() + 15))

    def paint(self, painter, option, index):
        name, unit = index.data(Qt.UserRole + 1)
        checked = index.data(Qt.CheckStateRole) == Qt.Checked.value
        hover = option.state & QStyle.State_MouseOver
        focus = option.state & QStyle.State_HasFocus and option.state & QStyle.State_KeyboardFocusChange
        rect = QRectF(option.rect).adjusted(3, 1, -3, -1)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#84847e"), 1) if focus else Qt.NoPen)
        painter.setBrush(QColor("#ecece8" if hover else "#f4f4f1" if checked else "#ffffff"))
        painter.drawRoundedRect(rect, 6, 6)
        check = QRectF(rect.left() + 11, rect.center().y() - 8, 16, 16)
        painter.setPen(QPen(QColor("#262622" if checked else "#bdbdb7"), 1))
        painter.setBrush(QColor("#262622" if checked else "#ffffff"))
        painter.drawRoundedRect(check, 4, 4)
        if checked:
            painter.setPen(QPen(Qt.white, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            x, y = check.left(), check.top()
            painter.drawPolyline([QPointF(x + 3.5, y + 8), QPointF(x + 7, y + 11.5), QPointF(x + 12.5, y + 4.5)])
        painter.setFont(option.font)
        painter.setPen(QColor("#252522"))
        inner = rect.adjusted(39, 0, -80, 0)
        painter.drawText(
            inner,
            Qt.AlignVCenter | Qt.AlignLeft,
            option.fontMetrics.elidedText(name, Qt.ElideMiddle, int(inner.width())),
        )
        painter.setPen(QColor("#62625d"))
        painter.drawText(rect.adjusted(0, 0, -14, 0), Qt.AlignVCenter | Qt.AlignRight, unit)
        painter.restore()


class _Selection(QWidget):
    """Wrap selected metrics without dropping their reference, side, units or removal button."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.arrange()

    def arrange(self):
        x = y = h = 0
        for chip in self.findChildren(QPushButton):
            if chip.isHidden():
                continue
            w, h = chip.sizeHint().width(), chip.sizeHint().height()
            if x and x + w > self.width():
                x, y = 0, y + h + 6
            chip.setGeometry(x, y, w, h)
            x += w + 7
        self.setFixedHeight(y + h)


class MetricPicker(QDialog):
    """Keep edits separate from the displayed set until the user applies them."""

    pickJoint = Signal()

    def __init__(self, parent, definitions, selected, *, live, space="", quality=None, target=None):
        super().__init__(parent)
        self.target = target
        self.follow = False
        title = "选择指标"
        if target == "chart":
            title = "选择曲线"
        elif target:
            title = f"机位 {int(target[3:])} 读数" if target.startswith("cam") and target[3:].isdigit() else "画面读数"
        self.setWindowTitle(title)
        self.setMinimumSize(330, 330)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        area = self.screen().availableGeometry()
        self.resize(min(660, area.width() - 40), min(590, area.height() - 52))
        self.definitions = definitions
        self.keys = list(selected)
        self.space = space
        self.quality = quality or {}
        self.available = {key for key, (_, u) in definitions.items() if applicable(key, u, space, self.quality)}
        self.scope = combo([({"2d": "二维投影", "mono": "单机估计", "3d": "多机三维"}.get(space, "当前方式"), True),
                            ("全部指标", False)])
        self.scope.setVisible(bool(space))
        self.scope.setAccessibleName("按分析方式筛选")
        self.scope.setFixedWidth(113)
        self.scope.currentIndexChanged.connect(self.filter)
        self.more_info = btn("区别", self.explain, kind="flat")
        self.more_info.setAccessibleName("了解二维和三维指标的区别")
        self.guide = label("二维角度取决于拍摄方向，单机估计和多机重建使用空间夹角。膝、肘伸直时接近 0°，"
                           "只能看出弯曲幅度，不能区分屈曲与过伸，也不能据此判断内外旋。"
                           "角度变化取最新连续有效段的最大值减最小值。水平朝向在跨越 ±180° 时按连续角度统计。"
                           "多机标定有尺度后才能报告米制位移，速度还要有可靠的时间记录。", "status", True)
        self.guide.hide()
        self.search = edit(hint="搜索指标或单位")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("搜索指标")
        self.part = combo([("全部部位", "")] + [(name, k) for k, name in _PARTS.items()])
        self.side = combo([("全部侧别", "")] + [(name, k) for k, name in _SIDE.items()])
        self.kind = combo([("全部类型", "")] + [(name, name) for name in _QUANTITIES])
        for control, caption in ((self.part, "身体部位"), (self.side, "侧别"), (self.kind, "指标类型")):
            control.setMinimumContentsLength(4)
            control.setAccessibleName(caption)
        self.options = MetricList()
        self.options.setItemDelegate(_MetricRow(self.options))
        self.options.setMouseTracking(True)
        self.options.setAccessibleName("指标与单位")
        self.options.setUniformItemSizes(True)
        self.options.setSelectionMode(QAbstractItemView.NoSelection)
        self.options.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.options.setStyleSheet(
            "QListWidget{background:white;border:1px solid #deded9;border-radius:8px;padding:3px;}"
        )
        self.empty = label("没有匹配的指标", "muted")
        self.empty.setAlignment(Qt.AlignCenter)
        self.hint = label("", "muted")
        self.hint.setStyleSheet("color:#84492f")
        self.accept_button = btn("应用", self.accept, primary=True)
        self.selected_row = _Selection()
        self.basket = [QPushButton(self.selected_row) for _ in range(3)]
        for i, chip in enumerate(self.basket):
            chip.clicked.connect(lambda checked=False, n=i: self.remove(n))
            chip.setCursor(Qt.PointingHandCursor)
            chip.setStyleSheet(
                "QPushButton{background:#f2f2ef;border:1px solid #e5e5df;border-radius:8px;padding:6px 9px;}"
                "QPushButton:hover{background:#e8e8e3;border-color:#c6c6bf;}"
                "QPushButton:focus{border-color:#85857e;}"
            )
        self.clear_button = btn("重置", self.reset, kind="flat")
        self.clear_button.setAccessibleName("清除筛选")
        self.pick_button = btn("点选关节", self.pickJoint.emit, "cal")
        self.pick_button.setVisible(live)
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 10, 12, 10)
        body.setSpacing(7)
        body.addWidget(box(label(title, "heading"), None, self.scope, self.more_info, gap=3))
        if target:
            self.link_button = btn("恢复跟随指标", self._follow, kind="flat")
            body.addWidget(box(label("同单位曲线" if target == "chart" else "仅调整本机位", "status"),
                               None, self.link_button))
        body.addWidget(self.guide)
        body.addWidget(box((self.search, 1), self.pick_button))
        body.addWidget(box(self.kind, self.part, self.side, self.clear_button, gap=4))
        body.addWidget(self.options, 1)
        body.addWidget(self.empty, 1)
        body.addWidget(self.selected_row)
        self.count = label("", "muted")
        body.addWidget(box(self.count, self.hint, None, btn("取消", self.reject), self.accept_button))
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.items = {}
        # Put the current selection in view on opening. Never reorder during editing.
        ordered = sorted(definitions, key=lambda k: _QUANTITIES.index(classify(k)[2]))
        for key in dict.fromkeys([*self.keys, *ordered]):
            name, unit = definitions[key]
            part, side, kind = classify(key)
            suffix = availability(key, unit)
            item = QListWidgetItem(f"{name}（{unit}）")
            item.setData(Qt.UserRole, key)
            item.setData(Qt.UserRole + 1, (name, unit))
            item.setToolTip(f"{name}（{unit}）\n{suffix}" + (
                "\n当前方式无法计算，已选指标可保留或移除。" if key not in self.available else ""))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if key in self.keys else Qt.Unchecked)
            self.options.addItem(item)
            previous = CSV_METRICS.get(key, ("", ""))[0]
            terms = f"{name} {unit} {kind} {key} {_PARTS[part]} {_SIDE[side]} {suffix} {previous}"
            if unit == "°" and part in ("knee", "elbow") and side in ("left", "right"):
                terms += " 弯曲 屈曲 屈伸 活动范围"
            self.items[key] = (item, (part, side, kind), terms.casefold() + " " + _search_form(terms))
        self.options.itemChanged.connect(self._changed)
        self.search.textChanged.connect(self.filter)
        for control in (self.part, self.side, self.kind):
            control.currentIndexChanged.connect(self.filter)
        self.filter()
        self._selected()

    def _follow(self):
        self.follow = True
        self.accept()

    def explain(self):
        self.guide.setVisible(self.guide.isHidden())
        self.more_info.setText("收起" if self.guide.isVisible() else "区别")

    def reset(self, part="", side=""):
        with (
            QSignalBlocker(self.part),
            QSignalBlocker(self.side),
            QSignalBlocker(self.kind),
        ):
            self.part.setCurrentIndex(self.part.findData(part))
            self.side.setCurrentIndex(self.side.findData(side))
            self.kind.setCurrentIndex(0)
        if self.search.text():
            self.search.clear()
        else:
            self.filter()

    def filter_joint(self, point):
        if chosen := joint_filter(point):
            self.reset(*chosen)

    def filter(self, *_):
        words = [(word, _search_form(word)) for word in self.search.text().casefold().split()]
        filters = self.part.currentData(), self.side.currentData(), self.kind.currentData()
        first = None
        narrow = self.space and self.scope.currentData()
        for k, (item, attributes, terms) in self.items.items():
            show = (not narrow or k in self.available) and all(not f or f == value for f, value in zip(filters, attributes)) and all(
                word in terms or (short and short in terms) for word, short in words
            )
            item.setHidden(not show)
            if show and first is None:
                first = item
        self.options.setVisible(first is not None)
        self.empty.setText("当前方式没有匹配项，可切换到全部指标" if narrow else "没有匹配的指标")
        self.empty.setVisible(first is None)
        self.options.setCurrentItem(first)
        self.clear_button.setEnabled(bool(words or any(filters)))
        if self.hint.text():
            self.hint.clear()
            self.count.setText(self._count_text())
        self.options.scrollToTop()

    def _changed(self, item):
        key = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked and key not in self.keys:
            if (self.target == "chart" and self.keys and
                    self.definitions[key][1] != self.definitions[self.keys[0]][1]):
                with QSignalBlocker(self.options):
                    item.setCheckState(Qt.Unchecked)
                self.hint.setText("请先移除不同单位的曲线")
                self.count.clear()
                return
            if len(self.keys) >= 3:
                with QSignalBlocker(self.options):
                    item.setCheckState(Qt.Unchecked)
                self.hint.setText("最多选 3 项，请先移除一项。")
                self.count.clear()
                return
            self.keys.append(key)
        elif item.checkState() == Qt.Unchecked and key in self.keys:
            self.keys.remove(key)
        self._selected()

    def remove(self, i):
        if i < len(self.keys):
            self.items[self.keys[i]][0].setCheckState(Qt.Unchecked)

    def _count_text(self):
        if not self.keys:
            return "隐藏此机位读数" if self.target and self.target != "chart" else "至少选择一项"
        return f"已选 {len(self.keys)} / 3"

    def _selected(self):
        self.hint.setText("")
        self.count.setText(self._count_text())
        self.accept_button.setEnabled(bool(self.keys or self.target and self.target != "chart"))
        for i, chip in enumerate(self.basket):
            if i < len(self.keys):
                name, unit = self.definitions[self.keys[i]]
                chip.setText(f"{name}  {unit}   ×")
                chip.setToolTip(f"移除{name}（{unit}）")
                chip.setAccessibleName(chip.toolTip())
            chip.setVisible(i < len(self.keys))
        self.selected_row.setVisible(bool(self.keys))
        self.selected_row.arrange()


class MetricTrace(Trace):
    """Inspect recorded samples without inventing intermediate values across a gap."""

    def __init__(self):
        super().__init__()
        self.labels = []
        self.hover = None
        self.setMouseTracking(True)
        self.setToolTip("")
        self.setAccessibleName("指标曲线，悬停查看记录值，滚轮缩放，右键平移，双击还原")

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        x = event.position().x()
        self.hover = x if 56 <= x <= 56 + self.span_pixels() and not self._drag_start else None
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def inspected(self):
        if self.hover is None or not self.samples:
            return None
        t = float(self.time_at(self.hover))
        i = bisect_left(self.samples, t, key=lambda pair: pair[0])
        if i and (i == len(self.samples) or t - self.samples[i - 1][0] <= self.samples[i][0] - t):
            i -= 1
        stamp = self.samples[i][0]
        left, right = self.bounds()
        if not left <= stamp <= right or abs(t - stamp) > 0.125:
            return t, [None] * len(self.labels)
        return stamp, [
            line[i][1] if i < len(line) and line[i][0] == stamp else None
            for line in (self.samples, *self.overlays)
        ]

    def paintEvent(self, event):
        if not any(
            value is not None and math.isfinite(value)
            for line in (self.samples, *self.overlays)
            for _, value in line
        ):
            return
        super().paintEvent(event)
        row = self.inspected()
        if row is None or not self.labels:
            return
        stamp, values = row
        left, right = self.bounds()
        x = 56 + self.span_pixels() * (stamp - left) / max(right - left, 1.0e-6)
        units = {unit for _, unit in self.labels}
        shared = next(iter(units)) if len(units) == 1 else ""
        lines = [(f"{stamp:.3f} 秒", shared)]
        for (name, unit), value in zip(self.labels, values):
            text = f"{value:.2f}" if value is not None and math.isfinite(value) else "—"
            lines.append((name, text if shared or text == "—" else f"{text} {unit}"))
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(pen("#60605b", 1))
            p.drawLine(QPointF(x, 6), QPointF(x, self.height() - 22))
            font = p.font()
            font.setPixelSize(13)
            p.setFont(font)
            fm = p.fontMetrics()
            value_width = max(fm.horizontalAdvance(text) for _, text in lines)
            w = min(self.width() - 8, max(fm.horizontalAdvance(name) for name, _ in lines) + 44 + value_width)
            step = min(20, max(15, (self.height() - 12) // len(lines)))
            h = len(lines) * step + 8
            u = min(max(4.0, x + 11 if x + w + 16 < self.width() else x - w - 11), self.width() - w - 4)
            p.setBrush(QColor("#f9ffffff"))
            p.setPen(pen("#d3d3ce", 1))
            p.drawRoundedRect(QRectF(u, 2, w, h), 6, 6)
            for i, (name, text) in enumerate(lines):
                p.setPen(QColor(self.styles[i - 1].color if 0 < i <= len(self.styles) else "#565651"))
                area = QRectF(u + 11, 6 + step * i, w - 22, step)
                p.drawText(
                    area,
                    Qt.AlignVCenter | Qt.AlignLeft,
                    fm.elidedText(name, Qt.ElideMiddle, max(1, int(w - 36 - value_width))),
                )
                p.drawText(area, Qt.AlignVCenter | Qt.AlignRight, text)

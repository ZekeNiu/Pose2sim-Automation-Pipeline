"""Atlas layer switches and structure selection for the motion viewer."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QFrame, QGraphicsDropShadowEffect, QListWidget, QListWidgetItem,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from .lab_atlas import TRACK_GROUPS
from .lab_ui import box, btn, combo, edit, label


_LAYER_BUTTON = """
    QPushButton {background:#f3f3ef; border:1px solid transparent; border-radius:6px;
        padding:2px; font-size:13px; min-height:20px; color:#656561}
    QPushButton:checked {background:#32322e; color:white}
    QPushButton:hover, QPushButton:focus {border-color:#8a8a84}
"""
_COMPACT = """
    QComboBox, QLineEdit {font-size:13px; padding:3px 6px; min-height:20px}
    QComboBox {padding-right:1px}
    QPushButton#flat {font-size:13px; padding:1px 4px; min-height:18px; border-radius:5px}
    QListWidget {background:white; border:1px solid #e1e1dc; padding:3px;
                 outline:none; font-size:13px; min-height:18px}
    QListWidget::item {height:26px; padding:0 3px; border-radius:4px}
    QListWidget::item:hover {background:#f3f3f0}
    QListWidget::item:selected {background:#e9e9e4; color:#22221f}
    QListWidget::indicator {width:15px; height:15px}
"""
_DEFAULTS = {
    "muscles": ("肌肉", True),
    "bones": ("骨骼", True), "joints": ("关节", False),
    "bellies": ("肌腹", True), "tendons": ("肌腱", True),
    "paths": ("肌肉路径", False), "curves": ("长度曲线", False),
}


class LayerPicker(QWidget):
    """The scope controls visibility. Search narrows the list for bulk or individual edits."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(_COMPACT)
        self.setMinimumSize(220, 240)
        self._items = {}
        self._fields = {}
        self._tracks = set()
        self._checked = set()
        self._scope = set()
        self._matched = set()
        self._restore = None
        self._pressed_item = None
        self.selected = frozenset()
        self.focus = ""
        self.switches = {}
        for attr, (name, on) in _DEFAULTS.items():
            switch = btn(name, None)
            switch.setCheckable(True)
            switch.setChecked(on)
            switch.setStyleSheet(_LAYER_BUTTON)
            switch.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            switch.toggled.connect(lambda value, field=attr: self._switch(field, value))
            self.switches[attr] = switch
            setattr(self, attr, on)

        self.high_res = btn("精细骨骼", None)
        self.shoulder = btn("肩带随动", None)
        self.shoulder.setToolTip("让肩胛骨和锁骨随手臂运动")
        for switch in (self.high_res, self.shoulder):
            switch.setStyleSheet(_LAYER_BUTTON)
            switch.setCheckable(True)
            switch.toggled.connect(self._bone_changed)
        self.bone_row = box((self.high_res, 1), (self.shoulder, 1), gap=4)
        self.set_bone_options(False, False)
        self.color_mode = "neutral"
        self.colors = {}
        for key, title in (("natural", "自然色"), ("neutral", "相对中立位"), ("rate", "伸缩方向")):
            switch = btn(title, lambda mode=key: self._color(mode))
            switch.setCheckable(True)
            switch.setAutoExclusive(True)
            switch.setStyleSheet(_LAYER_BUTTON)
            switch.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.colors[key] = switch
        self.region = combo([("全身", ""), "躯干", "上肢", "下肢", "头颈", ("有曲线", "tracks")])
        self.side = combo([("不限", "*"), ("左侧", "l"), ("右侧", "r"), ("中线", "")])
        self.layer = combo([("全层", ""), "浅层", "中层", "深层"])
        self.filters = (self.region, self.side, self.layer)
        for title, selector in zip(("部位", "侧别", "解剖层次"), self.filters):
            selector.setMinimumContentsLength(2)
            selector.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            selector.setAccessibleName(title)
            selector.setToolTip(title)
            selector.currentIndexChanged.connect(self._filter)
        self.search = edit("", "查找肌肉或肌腱")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("查找肌肉或肌腱")
        self.search.textChanged.connect(self._search)
        self.search.returnPressed.connect(self._first_match)
        self.count = label("", "muted")
        self.all_btn = btn("全部", self._all, kind="flat")
        self.all_btn.setToolTip("显示全部部位和层次，清除筛选")
        self.clear_btn = btn("清空", lambda: self._replace(set()), kind="flat")
        self.clear_btn.setToolTip("清空所有肌肉与肌腱的勾选")
        self.only_btn = btn("只看结果", lambda: self._replace(self._matched), kind="flat")
        self.only_btn.setToolTip("只显示本次搜索找到的结构，点击全部可恢复全身显示")
        self.list = QListWidget()
        self.list.setAccessibleName("肌肉与肌腱")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.list.itemChanged.connect(self._check)
        self.list.itemPressed.connect(self._pressed)
        self.list.itemClicked.connect(self._clicked)
        self.list.itemActivated.connect(lambda item: self.pick(item.data(Qt.UserRole)))
        self.empty = label("没有匹配的结构", "muted")
        self.empty.setAlignment(Qt.AlignCenter)
        self.current = label("")
        self.current.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.current.setStyleSheet("font-weight:600; font-size:13px")
        self.isolate = btn("单独", self._solo, kind="flat")
        self.isolate.setToolTip("单独显示选中的结构")
        cancel = btn("", lambda: self.pick(""), "close", kind="flat")
        cancel.setToolTip("取消突出显示")
        cancel.setAccessibleName("取消突出显示")
        self.active = box((self.current, 1), self.isolate, cancel, gap=3)
        self.readouts = box(*[(self.switches[k], 1) for k in ("paths", "curves")], gap=4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 4, 5, 2)
        layout.setSpacing(5)
        layout.addWidget(box(*[(self.switches[k], 1) for k in ("bones", "joints", "muscles", "bellies", "tendons")], gap=4))
        layout.addWidget(self.bone_row)
        layout.addWidget(box((self.colors["natural"], 3), (self.colors["neutral"], 5), (self.colors["rate"], 4), gap=3))
        layout.addWidget(box((self.region, 6), (self.side, 5), (self.layer, 5), gap=4))
        layout.addWidget(self.search)
        layout.addWidget(box(self.count, None, self.all_btn, self.clear_btn, self.only_btn, gap=2))
        layout.addWidget(self.list, 1)
        layout.addWidget(self.empty, 1)
        layout.addWidget(self.active)
        layout.addWidget(self.readouts)
        self.bind(None)

    def bind(self, atlas: dict | None, *, track_keys=None):
        """Accept the atlas metadata only. An optional mask excludes missing model paths."""
        self._fields.clear()
        self._items.clear()
        self._tracks.clear()
        self._pressed_item = None
        self.switches["joints"].setToolTip("显示全部关节，当前关节保持高亮")
        for field, (_, on) in _DEFAULTS.items():
            self._set_switch(field, on)
        with QSignalBlocker(self.list):
            self.list.clear()
            if atlas is not None:
                rows = zip(*(atlas[k] for k in ("keys", "names_en", "labels", "regions", "sides", "kinds")),
                           atlas.get("layers", [""] * len(atlas["keys"])), strict=True)
                for row in rows:
                    key, name, text, region, side, kind, layer = map(str, row)
                    if kind == "bone":
                        continue
                    if name in TRACK_GROUPS and (track_keys is None or key in track_keys):
                        self._tracks.add(key)
                    self._fields[key] = (region, side, layer, f"{text} {name} {key}".casefold())
                    item = QListWidgetItem(text)
                    item.setData(Qt.UserRole, key)
                    item.setToolTip(f"{text} · {region} {layer}\n{name}")
                    item.setCheckState(Qt.Checked)
                    self._items[key] = item
                # Keep paired structures adjacent and make tracked groups easy to find.
                for key in sorted(self._items, key=lambda k: (k not in self._tracks, self._fields[k][0], k)):
                    self.list.addItem(self._items[key])
        for field in (*self.filters, self.search, self.all_btn, self.clear_btn, *self.switches.values()):
            field.setEnabled(bool(self._items))
        for switch in self.colors.values():
            switch.setEnabled(bool(self._tracks))
        self.color_mode = "neutral" if self._tracks else "natural"
        self.colors[self.color_mode].setChecked(True)
        self._all()

    def set_bone_options(self, available, moving):
        self.bone_row.setVisible(available)
        self.shoulder.setVisible(moving)
        with QSignalBlocker(self.high_res), QSignalBlocker(self.shoulder):
            self.high_res.setChecked(available)
            self.shoulder.setChecked(moving)
            self.shoulder.setEnabled(available and moving)

    def _bone_changed(self):
        self.shoulder.setEnabled(self.high_res.isChecked())
        self.changed.emit()

    def _set_switch(self, field, on):
        with QSignalBlocker(self.switches[field]):
            self.switches[field].setChecked(on)
        setattr(self, field, on)

    def _switch(self, field, value):
        setattr(self, field, value)
        if field == "joints":
            self.switches[field].setToolTip("隐藏关节" if value else "显示全部关节")
        if field == "muscles":
            for key in ("bellies", "tendons"):
                self.switches[key].setEnabled(value)
            for switch in self.colors.values():
                switch.setEnabled(value and bool(self._tracks))
        self.changed.emit()

    def _color(self, mode):
        self.color_mode = mode
        self.changed.emit()

    def _reset_filters(self):
        for selector in self.filters:
            with QSignalBlocker(selector):
                selector.setCurrentIndex(0)
        with QSignalBlocker(self.search):
            self.search.clear()

    def _all(self):
        self._reset_filters()
        self._scope = set(self._items)
        self.focus = ""
        self._replace(self._scope)
        self.list.scrollToTop()

    def _filter(self):
        region, side, layer = (s.currentData() for s in self.filters)
        self._scope = {
            k for k, (r, s, level, _) in self._fields.items()
            if (not region or r == region or (region == "tracks" and k in self._tracks))
            and (side == "*" or side == s) and (not layer or layer == level)
        }
        if self._restore is not None:
            self._replace(self._restore)
        else:
            self._search()
            self._refresh()

    def _search(self):
        words = self.search.text().casefold().split()
        self._matched = {k for k in self._scope if all(w in self._fields[k][3] for w in words)}
        with QSignalBlocker(self.list):
            for k, item in self._items.items():
                item.setHidden(k not in self._matched)
        self.list.setVisible(bool(self._matched))
        self.empty.setVisible(not self._matched)
        self.empty.setText("没有匹配的结构" if self._items else "暂无解剖图谱")
        self.only_btn.setVisible(bool(words and self._matched))
        self._update_count()

    def _update_count(self):
        if self.search.text().strip():
            self.count.setText(f"找到 {len(self._matched)}")
        else:
            self.count.setText(f"已选 {len(self.selected)}")

    def _first_match(self):
        for i in range(self.list.count()):
            item = self.list.item(i)
            if not item.isHidden():
                self.pick(item.data(Qt.UserRole))
                break

    def _replace(self, checked, restore=None, refresh=True):
        self._checked = set(checked)
        self._restore = restore
        with QSignalBlocker(self.list):
            for key, item in self._items.items():
                item.setCheckState(Qt.Checked if key in checked else Qt.Unchecked)
        self._search()
        if refresh:
            self._refresh()

    def _pressed(self, item):
        self._pressed_item = item

    def _clicked(self, item):
        # A click on the checkbox only changes visibility. A click on the
        # label focuses the structure, even when it was previously unchecked.
        if item is self._pressed_item:
            self.pick(item.data(Qt.UserRole))
        self._pressed_item = None

    def _check(self, item):
        self._pressed_item = None
        self._restore = None
        key = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self._checked.add(key)
        else:
            self._checked.discard(key)
        self._refresh()

    def pick(self, key):
        if key and key not in self._items:
            return
        if key and key not in self._scope:
            self._reset_filters()
            self._scope = set(self._items)
            self._search()
        elif key and key not in self._matched:
            self.search.clear()
        if key:
            if self._restore is not None and key != self.focus:
                self._replace(self._restore, refresh=False)
            item = self._items[key]
            self._checked.add(key)
            with QSignalBlocker(self.list):
                item.setCheckState(Qt.Checked)
                self.list.setCurrentItem(item)
        self.focus = key or ""
        if not key and self._restore is not None:
            self._replace(self._restore)
        else:
            self._refresh()
        if key:
            QTimer.singleShot(0, self, self._reveal)

    def _solo(self):
        if self._restore is None:
            self._replace({self.focus}, restore=self._checked)
        else:
            self._replace(self._restore)

    def _refresh(self):
        self.selected = frozenset(self._scope & self._checked)
        if self.focus not in self.selected:
            self.focus = ""
        if not self.focus:
            with QSignalBlocker(self.list):
                self.list.setCurrentItem(None)
        self._update_count()
        self.active.setVisible(bool(self.focus))
        self.isolate.setText("还原" if self._restore is not None else "单独")
        self.isolate.setToolTip("还原之前勾选的结构" if self._restore is not None else "单独显示选中的结构")
        if self.focus:
            self._title()
        track = self.focus in self._tracks
        self.readouts.setVisible(track)
        if not track:
            self._set_switch("paths", False)
            self._set_switch("curves", False)
        self.changed.emit()

    def _reveal(self):
        if self.focus and self.focus in self._matched:
            self.list.scrollToItem(self._items[self.focus], QListWidget.EnsureVisible)

    def _title(self):
        title = self._items[self.focus].text()
        self.current.setToolTip(title)
        self.current.setText(self.current.fontMetrics().elidedText(title, Qt.ElideRight, self.width() - 95))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.focus:
            self._title()
            QTimer.singleShot(0, self, self._reveal)


def _layer_icon():
    svg = b'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
        <g stroke="#383833" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none">
        <path d="M2 7 L12 2 L22 7 L12 12 Z" fill="#e7e7e1"/>
        <path d="M2 12 L12 17 L22 12 M2 17 L12 22 L22 17"/></g></svg>'''
    pixmap = QPixmap(40, 40)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        QSvgRenderer(svg).render(painter)
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


class _LengthLegend(QWidget):
    """Keep the model draggable through its key, including on a narrow tile."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setStyleSheet("font-size:12px")
        self.setAccessibleName("相对中立位的肌肉肌腱长度")
        self.entries = []
        self.hide()

    def place(self, width, height, mode="neutral"):
        from .lab_muscle_colors import LONG, SHORT

        metrics = self.fontMetrics()
        moving = mode == "rate"
        self.setAccessibleName("肌肉正在伸长或缩短" if moving else "相对中立位的肌肉长度")
        items = ((LONG, "正在伸长"), (SHORT, "正在缩短")) if moving else ((LONG, "较长"), (SHORT, "较短"))
        sizes = [metrics.horizontalAdvance(text) + 15 for _, text in items]
        step = max(19, metrics.height() + 3)
        self.entries.clear()
        x, y, span = 9, 4, 0
        for (color, text), size in zip(items, sizes):
            if x > 9 and x + size + 9 > width:
                x, y = 9, y + step
            self.entries.append((x, y, size, step, color, text))
            x += size + 10
            span = max(span, x - 1)
        h = y + step + 4
        if h > height - 48 or span > width:
            self.hide()
            return
        self.setGeometry(8, height - h - 8, span, h)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(QColor(255, 255, 255, 231))
            p.setPen(QColor(38, 38, 33, 24))
            p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)
            for x, y, size, height, color, text in self.entries:
                p.setBrush(QColor(color))
                p.setPen(QColor(20, 20, 15, 38))
                p.drawEllipse(x, y + (height - 9) // 2, 9, 9)
                p.setPen(QColor("#494943"))
                p.drawText(x + 14, y, size - 13, height, Qt.AlignLeft | Qt.AlignVCenter, text)


class LayerOverlay(QWidget):
    """An anchored launcher and a non-modal in-window panel. Never reparent the GL widget."""

    openRequested = Signal()
    panelOpened = Signal()
    insetsChanged = Signal(int, int)

    def __init__(self, parent, picker=None):
        super().__init__(parent)
        self.picker = picker if picker is not None else LayerPicker()
        self.legend = _LengthLegend(parent)
        self.picker.changed.connect(self._place)
        self.button = btn("", self._toggle)
        self.button.setParent(self)
        self.button.setIcon(_layer_icon())
        self.button.setIconSize(QSize(18, 18))
        self.button.setAccessibleName("解剖图层")
        self.button.setToolTip("解剖图层")
        self.button.setStyleSheet("""
            QPushButton {border-radius:7px; background:white; border:1px solid #deded8;
                         font-size:12px; padding:1px 4px; min-height:18px}
            QPushButton:hover, QPushButton:focus {background:#ebebe7; border-color:#99998e}
        """)
        self.learn = btn("", None, "book")
        self.learn.setParent(self)
        self.learn.setIconSize(QSize(18, 18))
        self.learn.setAccessibleName("解剖学习")
        self.learn.setToolTip("解剖学习")
        self.learn.setCheckable(True)
        self.learn.setStyleSheet(self.button.styleSheet() +
                                "QPushButton:checked {background:#dceee8; border-color:#618a7a}")
        self.panel = QFrame(self)
        self.panel.setObjectName("layerPanel")
        self.panel.setStyleSheet("#layerPanel {background:white; border:1px solid #dbdbd4; border-radius:12px}")
        shadow = QGraphicsDropShadowEffect(self.panel)
        shadow.setOffset(0, 4)
        shadow.setBlurRadius(18)
        shadow.setColor(QColor(24, 24, 18, 40))
        self.panel.setGraphicsEffect(shadow)
        self.panel.hide()
        close = btn("", self.close_panel, "close", kind="help")
        close.setFixedSize(24, 24)
        close.setToolTip("收起图层")
        close.setAccessibleName("收起图层")
        self.body = QScrollArea()
        self.body.setStyleSheet("QScrollArea {background:white; border:0}")
        self.body.setWidgetResizable(True)
        self.body.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body.setWidget(self.picker)
        self.picker.setMinimumHeight(322)
        self.body.setMinimumSize(0, 0)
        self.body.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(2)
        layout.addWidget(box(label("解剖图层", "heading"), None, close, margins=(5, 0, 2, 0)))
        layout.addWidget(self.body, 1)
        self._loading = False
        self._inset_right = 0
        self._anim = QTimer(self)
        self._anim.setInterval(410)
        self._anim.timeout.connect(self._pulse)
        self._step = 0
        parent.installEventFilter(self)
        self._place()

    def _pulse(self):
        self._step = self._step % 3 + 1
        self.button.setText("载入中" + "·" * self._step)

    def set_loading(self, loading: bool):
        self._loading = bool(loading)
        self.button.setEnabled(not loading)
        self.learn.setEnabled(not loading)
        if loading:
            self.close_panel()
            self._pulse()
            self._anim.start()
        else:
            self._anim.stop()
            self.button.setText("")
        self._place()

    def _toggle(self):
        if not self.panel.isHidden():
            self.close_panel()
        elif self.picker._items:
            self.open_panel()
        elif not self._loading:
            self.openRequested.emit()

    def _place(self):
        tile = self.parentWidget()
        width = 136 if self._loading else 68
        # Leave the header's 24-pixel close button and a 6-pixel gap clear.
        self.setGeometry(max(0, tile.width() - width - 30), 0, width, 26)
        self.learn.setGeometry(0, 0, 32, 26)
        self.button.setGeometry(36, 0, width - 36, 26)
        if self.panel.isHidden():
            self._inset_right = 0
            self._place_legend()
            return
        outer = self.window()
        point = self.mapTo(outer, QPoint(width, self.height() + 4))
        # Stay left of the measurement column. On a short model tile only,
        # allow the popup to extend into the timeline inside this window.
        right = min(outer.width() - 6, point.x())
        w = min(286, max(1, right - 6))
        h = min(488, max(380, tile.height() - 36), max(1, outer.height() - 12))
        y = max(6, min(point.y(), outer.height() - h - 6))
        left = right - w
        origin = tile.mapTo(outer, QPoint()).x()
        if left - origin < 176 and origin >= w + 6:
            # With very narrow tiles, use the adjacent camera area.
            left = origin - w - 3
        self._inset_right = min(max(0, tile.width()-112), max(0, origin+tile.width()-left+4)) if left >= origin else 0
        self.panel.setGeometry(left, y, w, h)
        self._place_legend()

    def _place_legend(self):
        p = self.picker
        if not (self.isVisible() and not self._loading and p.muscles and p.bellies
                and p.selected and p.color_mode in ("neutral", "rate")):
            self.legend.hide()
            self.insetsChanged.emit(self._inset_right, 0)
            return
        tile = self.parentWidget()
        width = tile.width() - self._inset_right - 16
        self.legend.place(width, tile.height(), p.color_mode)
        self.insetsChanged.emit(self._inset_right, 0 if self.legend.isHidden() else self.legend.height()+6)

    def open_panel(self):
        self.panelOpened.emit()
        if self._loading or self.isHidden():
            return
        # Use the current host so a short tile can still show the controls.
        # Return it to the button on close, keeping ownership local.
        if self.panel.parentWidget() is not self.window():
            self.panel.setParent(self.window())
        self.panel.show()
        self._place()
        self.panel.raise_()
        QApplication.instance().installEventFilter(self)

    def close_panel(self):
        if self.panel.isHidden():
            # A direct comparison can bind the picker with its signals
            # blocked, without ever opening the panel.
            self._place_legend()
            return
        QApplication.instance().removeEventFilter(self)
        self.panel.hide()
        self.panel.setParent(self)
        self._place()

    def hideEvent(self, event):
        self.close_panel()
        self.legend.hide()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._place()
        self.raise_()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind in (QEvent.Resize, QEvent.Move):
            if watched is self.parentWidget() or (not self.panel.isHidden() and
                    isinstance(watched, QWidget) and watched.isAncestorOf(self)):
                self._place()
        elif not self.panel.isHidden():
            modal = QApplication.activeModalWidget()
            if modal is not None and modal is not self.window():
                return super().eventFilter(watched, event)
            if kind == QEvent.KeyPress and event.key() == Qt.Key_Escape and not QApplication.activePopupWidget():
                self.close_panel()
                return True
            if kind == QEvent.MouseButtonPress and not QApplication.activePopupWidget():
                here = event.globalPosition().toPoint()
                canvas = getattr(self.parentWidget(), "view", None)
                if canvas and canvas.rect().contains(canvas.mapFromGlobal(here)):
                    return False
                if (not self.panel.rect().contains(self.panel.mapFromGlobal(here))
                        and not self.rect().contains(self.mapFromGlobal(here))):
                    self.close_panel()
        return super().eventFilter(watched, event)

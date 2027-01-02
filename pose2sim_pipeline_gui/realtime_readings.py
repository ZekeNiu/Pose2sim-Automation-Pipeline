"""Editable readouts shared by the compact video layout and the chart column."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QBoxLayout, QFrame, QVBoxLayout, QSizePolicy, QWidget

from .lab_ui import box, btn, label
from .realtime_views import _formatted, metric_style


class Readings(QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.setMinimumWidth(300)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.signature = None
        self.pictures = {}
        self.fields = []
        self.cards = []
        self.extents = []
        self.cards_layout = QBoxLayout(QBoxLayout.LeftToRight)
        self.cards_layout.setSpacing(10)
        self.choose = btn("选择指标", panel.choose, "add")
        self.heading = label("指标", "heading")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 0, 4, 8)
        layout.setAlignment(Qt.AlignTop)
        header = box(self.heading, None, self.choose)
        header.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout.addWidget(header)
        layout.addLayout(self.cards_layout)
        self.column = False
        for i in range(3):
            card = QFrame()
            card.setObjectName("metricCell")
            card.setStyleSheet(
                "QFrame#metricCell {background:#f6f6f3;border-radius:10px;}"
                "QFrame#metricCell:hover {background:#efefeb;}"
            )
            card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            card.setMaximumHeight(105)
            select = btn("", lambda n=i: self.inspect(n), kind="flat")
            select.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            remove = btn("×", lambda n=i: self.remove(n), kind="flat")
            remove.setFixedWidth(30)
            remove.setStyleSheet("font-size:18px;color:#6d6e68;padding:1px")
            value = label("—", "number")
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            secondary = label("", "status")
            secondary.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
            secondary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            extent = label("", "status")
            extent.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            extent.setStyleSheet("font-size:13px;color:#54554f;")
            self.extents.append(extent)
            inner = QVBoxLayout(card)
            inner.setContentsMargins(12, 6, 8, 8)
            inner.setSpacing(2)
            inner.addWidget(box((select, 1), remove, gap=2))
            inner.addWidget(box((value, 5), (secondary, 4), gap=4))
            inner.addWidget(extent)
            self.cards_layout.addWidget(card, 1)
            self.cards.append(card)
            self.fields.append((select, [value, secondary], remove))

    def inspect(self, i):
        if i < len(self.panel.keys):
            self.panel._inspect(i)

    def remove(self, i):
        if i < len(self.panel.keys):
            self.panel.remove_metric(self.panel.keys[i])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def refresh(self):
        if self.isHidden():
            return
        p = self.panel
        other = next((k for k in self.pictures if k != p.reference), None)
        compare = p.space == "2d" and len(self.pictures) == 2 and p.reference in self.pictures
        signature = (
            tuple(p.keys),
            self.width(),
            self.column,
            tuple(self.pictures),
            compare,
            p.reference,
            p.space,
        )
        changed = signature != self.signature
        self.signature = signature
        if changed:
            side_by_side = self.width() >= len(p.keys) * (264 if compare else 235) + 14
            self.cards_layout.setDirection(QBoxLayout.LeftToRight if side_by_side else QBoxLayout.TopToBottom)
            self.heading.setText("指标" if not compare else f"指标　主机位 {int(p.reference[3:])}")
            for i, card in enumerate(self.cards):
                card.setVisible(i < len(p.keys))
        for key, (select, numbers, remove), extent in zip(p.keys, self.fields, self.extents):
            name, unit = p.definitions[key]
            if changed:
                color = metric_style(key).color
                select.setStyleSheet(
                    f"QPushButton{{color:{color};text-align:left;padding:2px 0;font-size:15px;font-weight:600;}}"
                    "QPushButton#flat:hover{background:transparent;}"
                )
                select.setText(name)
                select.setToolTip(f"{name}（{unit}）\n点击查看详情")
                select.setAccessibleName(name)
                remove.setAccessibleName(f"移除{name}")
                remove.setToolTip(remove.accessibleName())
                numbers[0].setStyleSheet("font-size:25px;font-weight:600")
                numbers[1].setStyleSheet("font-size:15px")
                numbers[1].setVisible(compare)
                extent.setVisible(unit == "°")
            if unit == "°":
                caption = p.range_caption(key)
                if extent.text() != caption:
                    extent.setText(caption)
            value = _formatted(p.primary.get(key), unit, 2 if unit.startswith("m") else 1)
            if numbers[0].text() != value:
                numbers[0].setText(value)
            if compare:
                extra = _formatted(self.pictures[other].angles.get(key), unit, 1)
                numbers[1].setText(f"机位 {int(other[3:])}   {extra}")

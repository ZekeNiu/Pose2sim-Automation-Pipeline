"""Let a task occupy its existing work area without entering another Qt event loop."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QListWidget,
    QScrollArea,
    QSplitter,
    QWidget,
)


class MetricList(QListWidget):
    """Use the whole row as one toggle, including on the analysis page."""

    def mousePressEvent(self, event):
        self.pressed_item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and self.pressed_item:
            self.setCurrentItem(self.pressed_item)
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and item and item is getattr(self, "pressed_item", None):
            item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)
            self.pressed_item = None
            return
        super().mouseReleaseEvent(event)


class _Surface(QScrollArea):
    def __init__(self, anchor, panel, side_width=None):
        # A direct child of a splitter would become an extra resizable pane.
        outer = anchor.parentWidget() if isinstance(anchor, QSplitter) else anchor
        super().__init__(outer or anchor)
        self.anchor = anchor
        self.side_width = side_width
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.viewport().setObjectName("paper")
        panel.setParent(self.viewport(), Qt.Widget)
        panel.setObjectName("paper")
        self.setWidget(panel)
        if side_width:
            self.setObjectName("metricDrawer")
            self.setStyleSheet("QScrollArea#metricDrawer {border-left:1px solid #dadad5;background:white;}")
            self.escape = QShortcut(QKeySequence.Cancel, self)
            self.escape.setContext(Qt.WidgetWithChildrenShortcut)
            self.escape.activated.connect(panel.reject)
        anchor.installEventFilter(self)
        if isinstance(panel, QDialog):
            panel.finished.connect(self.finish)
        else:
            panel.closed.connect(self.finish)
        panel.destroyed.connect(self.finish)
        if not isinstance(panel, QDialog):
            self.escape = QShortcut(QKeySequence.Cancel, self)
            self.escape.setContext(Qt.WidgetWithChildrenShortcut)
            self.escape.activated.connect(panel.close)

    def place(self):
        area = self.anchor.rect()
        if self.anchor is not self.parentWidget():
            area.moveTopLeft(self.anchor.pos())
        if self.side_width:
            area.setLeft(area.right() + 1 - min(area.width(), self.side_width))
        self.setGeometry(area)

    def eventFilter(self, obj, event):
        if obj is self.anchor and event.type() in (QEvent.Resize, QEvent.Move):
            self.place()
        return False

    def finish(self, *_):
        self.hide()
        self.deleteLater()


def present_inline(anchor: QWidget, panel: QWidget, *, side_width=None):
    """Own panel until its finished/closed signal. Keep the surrounding actions available."""
    surface = getattr(panel, "_inline_surface", None)
    if surface is None:
        if isinstance(panel, QFileDialog):
            panel.setLabelText(QFileDialog.LookIn, "位置")
            panel.setLabelText(QFileDialog.FileName, "文件名")
            panel.setLabelText(QFileDialog.FileType, "文件类型")
            panel.setLabelText(
                QFileDialog.Accept, "保存" if panel.acceptMode() == QFileDialog.AcceptSave else "打开"
            )
            panel.setLabelText(QFileDialog.Reject, "取消")
        surface = panel._inline_surface = _Surface(anchor, panel, side_width)
    surface.place()
    surface.show()
    surface.raise_()
    panel.show()
    panel.setFocus(Qt.OtherFocusReason)
    return surface

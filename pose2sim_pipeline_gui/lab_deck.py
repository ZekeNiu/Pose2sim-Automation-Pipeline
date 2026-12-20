"""Resizable views. Header drag changes tile order and never reparents the GL canvas."""

from PySide6.QtCore import Qt, QMimeData, Signal
from PySide6.QtGui import QDrag, QPainter, QColor
from PySide6.QtWidgets import (
    QMenu,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QScrollArea,
)
from .lab_ui import box, btn, label, icon
from .lab_canvas import StickView, ModelView, CameraView

MIME = "application/x-motionlab-view"


class Header(QWidget):
    def __init__(self, key, title, deck, can_close):
        super().__init__()
        self.key, self.deck = key, deck
        self.origin = None
        caption = label(title, "muted")
        grip = label("")
        grip.setPixmap(icon("grip", "#8d8e86", 15).pixmap(15, 15))
        for child in (caption, grip):
            child.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.text = caption
        items = [grip, caption, None]
        if can_close:
            close = btn("", lambda: deck.toggle(key, False), "close", kind="help")
            close.setFixedSize(24, 24)
            close.setToolTip("关闭画面")
            close.setAccessibleName("关闭" + title)
            items.append(close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        content = box(*items, gap=3)
        layout.addWidget(content)
        self.setCursor(Qt.OpenHandCursor)
        self.setFixedHeight(26)
        self.setToolTip("拖到其他画面上交换位置")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.origin = e.position()

    def mouseReleaseEvent(self, e):
        self.origin = None

    def mouseMoveEvent(self, e):
        if (
            self.origin is None
            or not e.buttons() & Qt.LeftButton
            or (e.position() - self.origin).manhattanLength() < 6
        ):
            return
        self.origin = None
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(MIME, str(self.key).encode())
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.exec(Qt.MoveAction)


class Tile(QWidget):
    def __init__(self, key, title, deck, view, can_close=True):
        super().__init__()
        self.key, self.deck = key, deck
        self.setAcceptDrops(True)
        self.header = Header(key, title, deck, can_close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.view = view
        layout.addWidget(self.header)
        layout.addWidget(view, 1)

    def dragEnterEvent(self, event):
        if (
            isinstance(event.source(), Header)
            and event.source().deck is self.deck
            and event.mimeData().hasFormat(MIME)
        ):
            self.header.setStyleSheet("background:#ecece7;border-radius:6px")
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.header.setStyleSheet("")

    def dropEvent(self, event):
        self.header.setStyleSheet("")
        if isinstance(event.source(), Header) and event.source().deck is self.deck:
            self.deck.swap(event.source().key, self.key)
            event.acceptProposedAction()


class Divider(QSplitterHandle):
    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setPen(QColor("#b8b8af" if self.underMouse() else "#e5e5df"))
            center = self.rect().center()
            if self.orientation() == Qt.Horizontal:
                p.drawLine(center.x(), 0, center.x(), self.height())
                p.fillRect(center.x() - 1, center.y() - 12, 3, 24, QColor("#b9b9af"))
            else:
                p.drawLine(0, center.y(), self.width(), center.y())
                p.fillRect(center.x() - 12, center.y() - 1, 24, 3, QColor("#b9b9af"))


class Splitter(QSplitter):
    def createHandle(self):
        return Divider(self.orientation(), self)


def split(*items, vertical=False, sizes=None):
    w = Splitter(Qt.Vertical if vertical else Qt.Horizontal)
    w.setChildrenCollapsible(False)
    w.setHandleWidth(9)
    for item in items:
        w.addWidget(item)
    if sizes:
        w.setSizes(sizes)
    return w


class ViewDeck(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.sticks = StickView()
        # Create GL before the top-level widget is shown, to avoid a native
        # surface recreation on the first switch from points to OpenSim.
        self.bones = ModelView()
        self.canvas = QStackedWidget()
        self.canvas.addWidget(self.sticks)
        self.canvas.addWidget(self.bones)
        self.main = Tile(-1, "关键点骨架", self, self.canvas)
        self.cams = split(vertical=True)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.cams)
        self.scroll.setMinimumWidth(146)
        self.tiles = []
        self.names = []
        self.visible = []
        self.unsynced = False
        self.row = split(self.scroll, self.main, sizes=[245, 495])
        self.scroll.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.row)

    def configure(self, names, reset=False):
        if not reset and self.names == names:
            return
        for w in self.tiles:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        self.names = list(names)
        self.visible = list(range(min(2, len(names))))
        self.unsynced = False
        self.tiles = []
        for i, name in enumerate(names):
            tile = Tile(i, name, self, CameraView())
            self.tiles.append(tile)
            self.cams.addWidget(tile)
        self.reset()

    def update_layout(self):
        for i, w in enumerate(self.tiles):
            w.setVisible(i in self.visible)
        self.scroll.setVisible(bool(self.visible))
        self.cams.setMinimumHeight(max(1, len(self.visible)) * 120)
        self.cams.setSizes(
            [180 if self.cams.widget(i).key in self.visible else 0 for i in range(self.cams.count())]
        )
        self.changed.emit()

    def swap(self, a, b):
        if a == b:
            return
        if -1 in (a, b):
            sizes = self.row.sizes()
            self.row.insertWidget(1 - self.row.indexOf(self.scroll), self.scroll)
            self.row.setSizes(sizes[::-1])
        else:
            ia, ib = (self.cams.indexOf(self.tiles[i]) for i in (a, b))
            self.cams.insertWidget(ib, self.tiles[a])
            self.cams.insertWidget(ia, self.tiles[b])
        self.changed.emit()

    def toggle(self, key, checked):
        if key == -1:
            self.main.setVisible(checked)
            if not checked and not self.visible and self.tiles:
                self.visible = [0]
        elif checked:
            if key not in self.visible:
                self.visible.append(key)
        elif key in self.visible:
            self.visible.remove(key)
        if not self.visible:
            self.main.show()
        self.update_layout()

    def reset(self):
        self.visible = list(range(min(2, len(self.tiles))))
        self.main.show()
        self.row.insertWidget(0, self.scroll)
        for i, tile in enumerate(self.tiles):
            self.cams.insertWidget(i, tile)
        self.update_layout()
        self.row.setSizes([240, 500])
        self.bones.reset_view()
        self.sticks.reset_view()

    def menu(self, anchor, file_mode, chart, reset_sizes):
        menu = QMenu(anchor)

        def item(text, state, callback):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(state)
            action.triggered.connect(callback)
            return action

        item("三维视图", not self.main.isHidden(), lambda checked: self.toggle(-1, checked)).setEnabled(
            bool(self.names)
        )
        item("趋势曲线", not chart.isHidden(), chart.setVisible)
        if self.names:
            menu.addSeparator()
            for i, name in enumerate(self.names):
                item(name, i in self.visible, lambda checked, j=i: self.toggle(j, checked))
            if file_mode:

                def unverified(value):
                    self.unsynced = value
                    self.changed.emit()

                menu.addSeparator()
                item("未核对帧号时按时间估看", self.unsynced, unverified)
        menu.addSeparator()

        def reset():
            self.reset()
            chart.show()
            reset_sizes()

        menu.addAction("恢复初始布局", reset)
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))
        menu.deleteLater()

    def show_images(self, images, points=None):
        for i in self.visible:
            if i >= len(self.tiles):
                continue
            title, image = images.get(i, ("等待画面", None))
            self.tiles[i].view.show_frame("" if image is not None else title, image, (points or {}).get(i))

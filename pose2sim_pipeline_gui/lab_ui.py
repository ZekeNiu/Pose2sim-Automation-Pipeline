"""Shared ink and paper controls for the desktop application."""

from __future__ import annotations

from PySide6.QtCore import Qt, QSize, Signal, QThread, QPointF
from PySide6.QtGui import QFont, QFontMetrics, QIcon, QPainter, QPixmap, QPalette, QColor, QPen, QTextOption
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QComboBox,
    QLineEdit,
    QCheckBox,
    QScrollArea,
    QSizePolicy,
    QFormLayout,
    QDialog,
    QPlainTextEdit,
    QTextEdit,
)

QSS = """
QWidget {color:#252522;font:14px "Microsoft YaHei UI";selection-background-color:#363632;selection-color:white;}
QWidget#shell, QWidget#rail, QWidget#bar {background:#eaeae7;}
QFrame#sheet {background:transparent;border:none;}
QWidget#paper,QScrollArea,QStackedWidget {background:white;border:none;}
QStackedWidget#workspace {background:#eaeae7;border:none;}
QLabel {background:transparent;}
QLabel#brand {font:600 23px "Segoe UI Variable Display";letter-spacing:-0.8px;}
QLabel#title {font-size:24px;font-weight:650;letter-spacing:-0.5px;}
QLabel#heading {font-size:16px;font-weight:600;}
QLabel#kicker {font:600 11px "Segoe UI";letter-spacing:1.4px;color:#797974;}
QLabel#muted {color:#70706a;font-size:13px;}
QLabel#metric {font:600 52px "Segoe UI Variable Display";letter-spacing:-1.8px;}
QLabel#unit {font:15px "Segoe UI";color:#6a6b66;}
QLabel#number {font:600 16px "Segoe UI";color:#292926;}
QLabel#status {font-size:13px;color:#555650;}
QPushButton {padding:7px 15px;border:1px solid #d9d9d4;border-radius:8px;background:white;font-weight:500;min-height:19px;}
QPushButton:hover {background:#f4f4f1;border-color:#b5b5ae;}
QPushButton:pressed {background:#e7e7e3;}
QPushButton[primary="true"],QPushButton[primary="true"]:checked {background:#242421;color:white;border-color:#242421;font-weight:600;}
QPushButton[primary="true"]:hover {background:#41413c;}
QPushButton[primary="true"]:pressed {background:#121210;}
QPushButton#nav {padding:11px 14px;text-align:left;background:transparent;border:1px solid transparent;border-radius:10px;color:#555650;font-size:15px;}
QPushButton#nav:hover,QPushButton#flat:hover {background:#deded9;}
QPushButton#nav:checked {background:#fff;border-color:#deded8;color:#161614;font-weight:600;}
QPushButton#nav:disabled,QPushButton#flat:disabled,QPushButton#tab:disabled {background:transparent;color:#aaa9a3;border-color:transparent;}
QPushButton#help {background:transparent;padding:0;border:0;border-radius:13px;}
QPushButton#help:hover {background:#eeeee9;}
QPushButton#help:focus {border:1px solid #817e70;}
QPushButton#flat {border:none;background:transparent;padding:6px 9px;font-size:13px;}
QPushButton#entry {text-align:left;padding:13px 16px;border:0;background:white;color:#4d4d49;}
QPushButton#entry:hover,QPushButton#entry:checked {background:#f2f2ef;color:#1b1b19;}
QPushButton:disabled,QPushButton[primary="true"]:disabled {color:#979790;background:#f1f1ee;border:1px solid #eaeae6;}
QPushButton:focus {border:1px solid #817e70;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QTextEdit,QPlainTextEdit,QListWidget,QTableWidget {
 background:#fafaf8;border:1px solid #deded9;border-radius:7px;min-height:21px;padding:6px 10px;
}
QComboBox {padding-right:14px;}
QComboBox::drop-down {border:0;width:23px;}
QComboBox::down-arrow {image:none;}
QComboBox:hover:enabled {border-color:#b9b9b1;}
QComboBox QAbstractItemView {background:white;outline:0;padding:5px;}
QLineEdit:focus,QComboBox:focus,QTextEdit:focus,QPlainTextEdit:focus {border:1px solid #73736a;background:white;}
QComboBox:disabled,QLineEdit:disabled,QCheckBox:disabled {color:#999991;}
QCheckBox {spacing:8px;padding:4px 0;}
QCheckBox::indicator {width:16px;height:16px;background:white;border:1px solid #c5c5bd;border-radius:5px;}
QCheckBox::indicator:hover {border-color:#706f66;}
QCheckBox::indicator:checked {background:#2c2c28;border-color:#2c2c28;}
QCheckBox::indicator:checked:disabled {background:#abab9f;border-color:#abab9f;}
QCheckBox:focus {color:#605333;}
QFrame#rule {background:#e7e7e2;border:none;}
QFrame#tabs {background:#eeeee9;border:1px solid #e4e4df;border-radius:9px;}
QPushButton#tab {background:transparent;border:1px solid transparent;color:#64645e;font-size:13px;padding:5px 12px;}
QPushButton#tab:checked {background:white;border:1px solid #dadad4;color:#141412;font-weight:600;border-radius:6px;}
QPushButton#tab:hover:!checked {color:#151513;}
QScrollBar:vertical {background:transparent;width:9px;margin:2px;}
QScrollBar::handle:vertical {background:#cccac3;min-height:30px;border-radius:2px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QSlider::groove:horizontal {height:4px;border-radius:2px;background:#e5e5e0;}
QSlider::sub-page:horizontal {background:#30302d;border-radius:2px;}
QSlider::handle:horizontal {background:white;border:2px solid #242421;width:11px;margin:-5px 0;border-radius:7px;}
QMenu {background:white;padding:6px;border-radius:8px;border:1px solid #d6d7d1;}
QMenu::item {padding:7px 26px 7px 24px;border-radius:5px;color:#242420;}
QMenu::item:selected {background:#edeee9;}
QMenu::separator {height:1px;margin:5px;background:#e3e3df;}
QToolTip {color:#252522;background:#fafaf8;border:1px solid #d6d7d1;padding:6px;}
QSplitter::handle {background:#e8e8e4;}
"""

PATHS = {
    "help": "M12 21.3a9.3 9.3 0 1 1 0-18.6 9.3 9.3 0 1 1 0 18.6 M9.3 9a2.8 2.8 0 1 1 4.2 2.4Q12 12.3 12 13.9 M12 17v.1",
    "edit": "M4 20l1-5L16 4a2.8 2.8 0 0 1 4 4L9 19z M14 6l4 4 M13 20h7",
    "layout": "M3 4h18v16H3z M11 4v16 M3 12h8",
    "grip": "M9 6h.1M9 12h.1M9 18h.1M15 6h.1M15 12h.1M15 18h.1",
    "close": "M6 6l12 12M18 6L6 18",
    "machine": "M3 4h18v13H3z M8 21h8m-4-4v4M6 8h4",
    "folder": "M2.5 5h7l2 2h10v12h-19z M3 10h18",
    "cal": "M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5 M8 12a4 4 0 1 1 8 0a4 4 0 1 1-8 0 M12 5v3m0 8v3m-7-7h3m8 0h3",
    "cam": "M3 5.5h12v13H3zM15 10l6-3v10l-6-3",
    "tune": "M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
    "pulse": "M2 12h5l3-8 4 16 3-8h5",
    "book": "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    "play": "M6 4l13 8-13 8z",
    "pause": "M8 5v14M16 5v14",
    "stop": "M5 5h14v14H5z",
    "add": "M5 12h14m-7-7v14",
    "prev": "M15 5l-7 7 7 7",
    "next": "M9 5l7 7-7 7",
    "save": "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    "open": "M9 5H4v15h15v-5M13 4h7v7m0-7-11 11",
    "back": "M5 10a8 8 0 1 1 1 7M5 5v5h5",
    "bars": "M4 18V9m5 9V3m5 15v-5m5 5V6",
}


def icon(name, color="#3b3b36", size=19):
    if name == "mark":
        from .lab_brand import application_icon

        return application_icon()
    src = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[name]}" '
        f'fill="none" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    with QPainter(pix) as painter:
        QSvgRenderer(src.encode()).render(painter)
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def style(app):
    app.setStyle("Fusion")
    palette = app.palette()
    for key, hexcode in [
        (QPalette.Highlight, "#373733"),
        (QPalette.HighlightedText, "#ffffff"),
        (QPalette.Window, "#ffffff"),
        (QPalette.Base, "#ffffff"),
        (QPalette.Text, "#232320"),
        (QPalette.WindowText, "#232320"),
        (QPalette.ToolTipBase, "#fafaf8"),
        (QPalette.ToolTipText, "#232320"),
        (QPalette.Button, "#f6f6f4"),
        (QPalette.ButtonText, "#232320"),
        (QPalette.Link, "#484843"),
        (QPalette.PlaceholderText, "#93938d"),
    ]:
        palette.setColor(key, QColor(hexcode))
    app.setPalette(palette)
    app.setStyleSheet(QSS)


class _Sheet(QFrame):
    """Paint only the paper edge. A live video tree must never be blurred or cached."""
    def paintEvent(self, event):
        if self.property("embedded"):
            return
        from PySide6.QtCore import QRectF
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        paper = QRectF(self.rect()).adjusted(3.5, 1.5, -3.5, -5.5)
        for spread, alpha in ((3, 4), (2, 5), (1, 7)):
            painter.setBrush(QColor(35, 35, 30, alpha))
            painter.drawRoundedRect(paper.translated(0, 1.5).adjusted(-spread, -spread, spread, spread),
                                    16 + spread, 16 + spread)
        painter.setPen(QColor("#dcdcd7"))
        painter.setBrush(Qt.white)
        painter.drawRoundedRect(paper, 16, 16)
        painter.end()


def box(*items, vertical=False, gap=10, margins=(0, 0, 0, 0), name=""):
    widget = _Sheet() if name == "sheet" else QFrame() if name == "tabs" else QWidget()
    widget.setObjectName(name)
    layout = (QVBoxLayout if vertical else QHBoxLayout)(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    for item in items:
        if item is None:
            layout.addStretch()
        elif isinstance(item, tuple):
            layout.addWidget(*item)
        elif isinstance(item, int):
            layout.addSpacing(item)
        else:
            layout.addWidget(item)
    return widget


def col(*items, **kw):
    return box(*items, vertical=True, **kw)


def line(vertical=False):
    w = QFrame()
    w.setObjectName("rule")
    w.setFixedWidth(1) if vertical else w.setFixedHeight(1)
    return w


def label(text, kind="", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(kind)
    w.setWordWrap(wrap)
    return w


def note(text):
    return label(text, "muted", True)


def btn(text, fn, symbol="", primary=False, kind=""):
    w = QPushButton(text)
    w.setCursor(Qt.PointingHandCursor)
    w.setObjectName(kind)
    if primary:
        w.setProperty("primary", True)
    if symbol:
        w.setIcon(icon(symbol, "white" if primary else "#43443d"))
        w.setIconSize(QSize(18, 18))
    if fn:
        w.clicked.connect(lambda _=False: fn())
    return w


class Picker(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(
                QPen(
                    QColor("#55554e" if self.isEnabled() else "#bdbdb7"),
                    1.4,
                    Qt.SolidLine,
                    Qt.RoundCap,
                    Qt.RoundJoin,
                )
            )
            x, y = self.width() - 16, self.height() / 2
            p.drawPolyline([QPointF(x - 3.5, y - 1.6), QPointF(x, y + 1.8), QPointF(x + 3.5, y - 1.6)])


def combo(items):
    w = Picker()
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(5)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    for item in items:
        if isinstance(item, tuple):
            w.addItem(*item)
        else:
            w.addItem(item, item)
    return w


def edit(value="", hint=""):
    w = QLineEdit(str(value))
    w.setPlaceholderText(hint)
    return w


class Check(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            with QPainter(self) as p:
                p.setRenderHint(QPainter.Antialiasing)
                p.setPen(QPen(QColor("white"), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                y = self.height() / 2
                p.drawPolyline([QPointF(4.8, y), QPointF(8, y + 3), QPointF(13.5, y - 3.3)])


def check(text, checked=False):
    w = Check(text)
    w.setChecked(checked)
    return w


def form(*items):
    widget = QWidget()
    layout = QFormLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(22)
    layout.setVerticalSpacing(13)
    layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    for key, item in items:
        layout.addRow(key, item)
    return widget


def scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    widget.setObjectName("paper")
    area.setWidget(widget)
    return area


def start_tab(stack, controls, i):
    stack.setCurrentIndex(i)
    controls[i].setChecked(True)


def tabs(names, callback):
    buttons = []
    for i, name in enumerate(names):
        item = btn(name, lambda n=i: callback(n), kind="tab")
        item.setCheckable(True)
        item.setAutoExclusive(True)
        # Qt caches the normal label width before applying the checked font.
        # Reserve both states to avoid clipping mixed Chinese and Latin labels.
        item.ensurePolished()
        active_font = QFont(item.font())
        active_font.setWeight(QFont.Weight.DemiBold)
        item.setMinimumWidth(QFontMetrics(active_font).horizontalAdvance(name) + 30)
        buttons.append(item)
    buttons[0].setChecked(True)
    return box(*buttons, gap=1, margins=(3, 3, 3, 3), name="tabs"), buttons


def prompt(parent, title, width=420):
    """Use the application heading, margins and controls with a native movable window."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("MotionLab")
    dialog.setAccessibleName(title)
    dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    dialog.setMinimumWidth(width)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 21, 24, 21)
    layout.setSpacing(16)
    heading = label(title, "heading", wrap=True)
    heading.ensurePolished()
    if heading.minimumSizeHint().width() > width - 48:
        # A path or project name can be one unbroken word. Permit soft wraps.
        heading.setText("\u200b".join(title))
    layout.addWidget(heading)
    return dialog, layout


def _question(parent, title, text, primary, alternate=None):
    dialog, layout = prompt(parent, title, 470 if alternate else 440)
    # Long file paths should wrap and remain available for copying, even on a small screen.
    body = QTextEdit()
    body.setReadOnly(True)
    body.setFocusPolicy(Qt.ClickFocus)
    body.setStyleSheet("QTextEdit{border:none;background:white;padding:0;color:#484842;}")
    body.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
    body.document().setDocumentMargin(0)
    body.setPlainText(str(text))
    layout.addWidget(body)
    cancel = btn("取消", dialog.reject)
    cancel.setDefault(True)
    actions = [cancel, btn(primary, dialog.accept, primary=True)]
    if alternate:
        actions.insert(1, btn(alternate, lambda: dialog.done(2)))
    layout.addWidget(box(None, *actions))
    dialog.ensurePolished()
    dialog.setFixedWidth(max(dialog.minimumWidth(), layout.minimumSize().width()))
    body.ensurePolished()
    body.document().setDefaultFont(body.font())
    # QTextEdit defaults to a 640 px viewport before its first show. Measure at
    # the final text width, including the scrollbar allowance for long notices.
    body.setLineWrapMode(QTextEdit.FixedPixelWidth)
    body.setLineWrapColumnOrWidth(dialog.width() - layout.contentsMargins().left() * 2 - 12)
    body.setFixedHeight(min(320, int(body.document().size().height()) + 4))
    cancel.setFocus()
    result = dialog.exec()
    dialog.deleteLater()
    return result


def confirm(parent, title, text, action="继续"):
    return _question(parent, title, text, action) == QDialog.Accepted


def choice(parent, title, text, primary, alternate):
    """Return 1 for the primary action, 2 for the alternative or 0 for dismissal."""
    return _question(parent, title, text, primary, alternate)


def text_input(parent, title, label, text="", *, multiline=False):
    dialog, layout = prompt(parent, title)
    field = QPlainTextEdit() if multiline else edit(text)
    field.setAccessibleName(label)
    if multiline:
        field.setPlainText(text)
        field.setFixedHeight(120)
        field.setTabChangesFocus(True)
    else:
        field.selectAll()
    if label and multiline:
        subject = note("")
        subject.ensurePolished()
        subject.setText(subject.fontMetrics().elidedText(label, Qt.ElideMiddle, 368))
        subject.setToolTip(label)
        layout.addWidget(subject)
    layout.addWidget(form((label, field)) if label and not multiline else field)
    save = btn("保存" if multiline else "确定", dialog.accept, primary=True)
    if not multiline:
        save.setEnabled(bool(text.strip()))
        field.textChanged.connect(lambda value: save.setEnabled(bool(value.strip())))
    save.setDefault(True)
    layout.addWidget(box(None, btn("取消", dialog.reject), save))
    field.setFocus()
    accepted = dialog.exec() == QDialog.Accepted
    value = field.toPlainText() if multiline else field.text()
    dialog.deleteLater()
    return (value if accepted else text), accepted


class Task(QThread):
    result = Signal(object)
    log = Signal(str)
    error = Signal(str)

    def __init__(self, parent, work):
        super().__init__(parent)
        self.work = work

    def run(self):
        try:
            self.result.emit(self.work(self.log.emit))
        except Exception as exc:
            self.error.emit(str(exc) or type(exc).__name__)


def help_btn(parent, title, body):
    """Show instructions only when the user asks for them."""
    from PySide6.QtWidgets import QTextBrowser

    def show_help():
        dialog, layout = prompt(parent, title, 540)
        dialog.resize(540, 410)
        browser = QTextBrowser()
        browser.setOpenLinks(False)
        browser.setStyleSheet("QTextBrowser{background:white;border:0;}")
        browser.setMarkdown(body() if callable(body) else body)
        layout.addWidget(browser, 1)
        layout.addWidget(box(None, btn("知道了", dialog.accept, primary=True)))
        dialog.exec()
        dialog.deleteLater()

    w = btn("", show_help, "help", kind="help")
    w.setToolTip(title)
    w.setAccessibleName("帮助 · " + title)
    w.setFixedSize(27, 27)
    return w

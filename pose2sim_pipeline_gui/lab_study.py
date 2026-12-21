"""A view of the offline anatomy catalog in the replay sidebar."""
from __future__ import annotations

from html import escape
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy, QTextBrowser

from .lab_ui import btn, label, combo, box
from .lab_learning import lookup


def _link(caption, url):
    if not url.startswith("https://"):
        return escape(caption)
    return f'<a style="color:#5a7269" href="{escape(url)}">{escape(caption)}</a>'


def card_html(name, lesson, original=False):
    parts = [f'<h3 style="margin:0 0 8px 0;color:#263930">{escape(name)}</h3>']
    if lesson:
        if lesson.name not in name:
            parts.append(f'<p style="color:#606860">{escape(lesson.name)}</p>')
        originals = dict(lesson.originals) if original else {}
        for title, text in lesson.fields:
            parts.append(f'<p style="margin:14px 0 4px 0;color:#526e61"><b>{escape(title)}</b></p>'
                         f'<p style="margin:0;line-height:136%">{escape(originals.get(title, text)).replace(chr(10), "<br>")}</p>')
        sources = []
        for caption, url in lesson.sources:
            if "wikipedia.org/" in url:
                caption = "维基百科《" + caption + "》"
            sources.append(_link(caption, url))
        parts.append('<p style="margin-top:20px;font-size:12px;color:#73766d">' +
                     '<br>'.join(sources + [_link(lesson.license, lesson.license_url)]) + '</p>')
    return "".join(parts)


class StudyPanel(QWidget):
    finished = Signal()
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(230)
        close = btn("", self.finished.emit, "close", kind="help")
        close.setToolTip("返回观察指标")
        close.setAccessibleName(close.toolTip())
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), self, self.finished.emit)
        self.escape.setContext(Qt.WidgetWithChildrenShortcut)
        self.choose = combo([])
        self.choose.setAccessibleName("查找肌肉")
        self.choose.setEditable(True)
        self.choose.setInsertPolicy(self.choose.InsertPolicy.NoInsert)
        self.choose.completer().setFilterMode(Qt.MatchContains)
        self.choose.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.choose.lineEdit().setPlaceholderText("输入肌肉名称")
        self.choose.activated.connect(self._select)
        self.article = QTextBrowser()
        self.article.setOpenExternalLinks(True)
        self.article.setStyleSheet("QTextBrowser {border:none;background:transparent;font-size:14px}")
        self.article.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.original = btn("查看原文", None, kind="flat")
        self.original.setCheckable(True)
        self.original.toggled.connect(self.render)
        self.catalog = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 6, 4)
        layout.setSpacing(8)
        layout.addWidget(box(label("解剖学习", "heading"), None, close))
        layout.addWidget(self.choose)
        layout.addWidget(self.article, 1)
        layout.addWidget(self.original)
        self.bind(None)

    def _select(self, index):
        key = self.choose.itemData(index)
        if key:
            self.picked.emit(key)

    def bind(self, atlas):
        self.catalog.clear()
        self.choose.clear()
        if atlas is not None:
            for key, name, title, kind in zip(*(atlas[k] for k in ("keys", "names_en", "labels", "kinds"))):
                if kind != "bone":
                    self.catalog[str(key)] = (str(title), lookup(str(name)))
            for key, (title, lesson) in sorted(self.catalog.items(), key=lambda i: i[1][0].lstrip("左右")):
                if lesson:
                    self.choose.addItem(title, key)
        self.key = None
        self.show_key("")

    def show_key(self, key):
        if self.key == key:
            return
        self.key = key
        with QSignalBlocker(self.original):
            self.original.setChecked(False)
        self.choose.setCurrentIndex(self.choose.findData(key))
        self.render()

    def render(self):
        name, lesson = self.catalog.get(self.key, ("", None))
        self.original.setVisible(bool(lesson and lesson.originals))
        self.original.setText("查看中文" if self.original.isChecked() else "查看原文")
        if name:
            self.article.setHtml(card_html(name, lesson, self.original.isChecked()))
        else:
            self.article.setPlainText("点击模型上的肌肉，或在上方查找肌肉。")
        self.article.verticalScrollBar().setValue(0)

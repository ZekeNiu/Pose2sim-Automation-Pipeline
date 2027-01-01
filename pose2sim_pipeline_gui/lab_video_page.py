"""Video workspace. Only the desktop controller publishes an accepted draft."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

from PySide6.QtCore import QEvent, QMimeData, QSignalBlocker, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDrag, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog,
    QLabel, QListWidget, QListWidgetItem, QMenu, QMessageBox, QSizePolicy, QStyle,
    QStyledItemDelegate, QVBoxLayout, QWidget,
)

from .lab_canvas import CameraView
from .lab_projects import videos
from .lab_recording_dialog import RecordingDialog, folder_hint
from .lab_ui import box, btn, col, confirm, label, line, scroll
from .trial_recordings import Recording, TrialSheet, assess, camera_name, inspect_sheet, read_sheet
from .workspace import ProjectWorkspace, VIDEO_EXTENSIONS


def _summary(sheet, status):
    """Show the missing direction at a glance, retaining full names in the detail pane."""
    if status.complete:
        return "已收齐"
    if status != assess(sheet) or status.conflicts:
        return "需核对"
    if any(not r.camera for r in sheet.recordings):
        return "待分配"
    if not sheet.plan:
        return "收齐情况未知"
    occupied = {r.camera for r in sheet.recordings}
    if not occupied:
        return "待添加"
    missing = [camera_name(sheet.plan, i) for i in range(1, len(sheet.plan) + 1) if i not in occupied]
    if len(missing) == 1:
        return "缺" + re.sub(r"\s+\d+(?:\.\d+)?°$", "", missing[0])
    return f"缺 {len(missing)} 路"


class _TrialRow(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(100, 66)

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        selected = option.state & QStyle.State_Selected
        if selected or option.state & QStyle.State_MouseOver:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#ebebe7" if selected else "#f6f6f3"))
            painter.drawRoundedRect(option.rect.adjusted(0, 2, -2, -2), 8, 8)
        title, status = index.data().rsplit("\n", 1)
        font = QFont(option.font)
        font.setPixelSize(15)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#252522"))
        area = option.rect.adjusted(10, 9, -9, -33)
        painter.drawText(area, Qt.AlignVCenter, QFontMetrics(font).elidedText(title, Qt.ElideMiddle, area.width()))
        painter.setFont(option.font)
        painter.setPen(QColor("#87551d" if status.startswith(("缺", "需")) else "#62625b"))
        painter.drawText(area.translated(0, 23), Qt.AlignVCenter,
                         QFontMetrics(option.font).elidedText(status, Qt.ElideRight, area.width()))
        painter.restore()


class _Caption(QLabel):
    """Keep both the identifying prefix and the end of a long filename."""
    def __init__(self, text, kind=""):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setText(text)
        self.setObjectName(kind)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setToolTip(text)

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setPen(self.palette().windowText().color())
            display = self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, self.width())
            painter.drawText(self.rect(), Qt.AlignVCenter, display)


def _can_copy(event):
    urls = event.mimeData().urls()
    return bool(event.possibleActions() & Qt.CopyAction and urls and all(url.isLocalFile() for url in urls))


class _Preview(CameraView):
    """Read a single project-local frame. Never open the path stored in origin."""
    def __init__(self, tile):
        super().__init__()
        self.tile = tile
        self.press = None
        self.loaded = False
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("点击播放原片，拖到其他机位调整对应关系" if tile.editable else "点击播放原片")

    def load(self):
        if self.loaded:
            return
        import cv2

        self.loaded = True
        path = self.tile.recording.path
        frame = None
        try:
            if path.is_file() and path.absolute() == path.resolve():
                cap = cv2.VideoCapture(str(path))
                try:
                    _, frame = cap.read()
                finally:
                    cap.release()
                if frame is not None and max(frame.shape[:2]) > 800:
                    ratio = 800 / max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        except (OSError, cv2.error):
            frame = None
        self.show_frame("无法预览，请检查原片" if frame is None else "", frame)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.press = event.position().toPoint()

    def mouseReleaseEvent(self, event):
        if self.press is not None and self.rect().contains(event.position().toPoint()):
            self.tile.open_original()
        self.press = None

    def mouseMoveEvent(self, event):
        if self.press is None or not self.tile.editable or not event.buttons() & Qt.LeftButton:
            return
        if (event.position().toPoint() - self.press).manhattanLength() < QApplication.startDragDistance():
            return
        self.press = None
        drag = QDrag(self)
        data = QMimeData()
        data.setData("application/x-motionlab-clip", b"clip")
        drag.setMimeData(data)
        drag.setPixmap(self.grab().scaledToWidth(136, Qt.SmoothTransformation))
        drag.exec(Qt.MoveAction)


class _Tile(QWidget):
    def __init__(self, page, camera, row, folder=""):
        super().__init__()
        self.page, self.camera, self.row = page, camera, row
        self.editable = page.editable
        self.recording = page.sheet.recordings[row] if row is not None else None
        self.setAcceptDrops(self.editable)
        self.setMinimumWidth(160)
        self.add = self.more = self.preview = None
        view = camera_name(page.sheet.plan, camera) if camera else ("待分配" if self.recording else "录像")
        self.heading = _Caption(view, "heading")
        self.caption = _Caption("", "muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        layout.addWidget(self.heading)
        if self.recording:
            self.frame = self.preview = _Preview(self)
            self.more = btn("•••", None)
            self.more.setAccessibleName(f"{view}，录像操作")
            self.more.setFixedSize(38, 28)
            self.more.setStyleSheet("""
                QPushButton {color:white; background:rgba(30,30,27,150); border:none; padding:0; border-radius:7px}
                QPushButton:hover {background:#292926}
                QPushButton::menu-indicator {image:none}
            """)
            self.more.setMenu(self._menu())
            overlay = QVBoxLayout(self.preview)
            overlay.setContentsMargins(8, 8, 8, 8)
            overlay.addWidget(self.more, 0, Qt.AlignTop | Qt.AlignRight)
            source = Path(self.recording.origin or self.recording.path)
            caption = f"{Path(folder).as_posix()} / {source.name}" if folder else source.name
            self.caption.setToolTip(f"来源　{source}\n项目内　{self.recording.path}")
            self.caption.setText(caption)
            self.preview.setAccessibleName(f"{view}　{caption}")
        else:
            self.frame = QFrame()
            self.frame.setObjectName("emptyView")
            self.frame.setStyleSheet("QFrame#emptyView{background:white; border:1px dashed #bcbcb6; border-radius:9px}")
            content = QVBoxLayout(self.frame)
            if self.editable:
                self.add = btn("添加录像", lambda: page.browse(camera), "add", True)
                self.add.setAccessibleName(f"{view}，添加录像")
                self.add.setToolTip("选择录像或拖入文件。一次添加多份时可逐一分配。")
                content.addWidget(self.add, 0, Qt.AlignCenter)
            else:
                content.addWidget(label("暂无录像"), 0, Qt.AlignCenter)
        layout.addWidget(self.frame)
        layout.addWidget(self.caption)

    def _menu(self):
        menu = QMenu(self.more)
        menu.addAction("播放原片", self.open_original)
        menu.addAction("查看来源", self.details)
        if self.editable:
            menu.addSeparator()
            destinations = list(self.page.destinations(self.row))
            if destinations:
                move = QMenu("调整机位" if self.camera else "分配机位", menu)
                # PySide ties a submenu returned by QAction.menu() to that wrapper.
                self.move_action = menu.addMenu(move)
                for camera, text in destinations:
                    action = move.addAction(text.replace("&", "&&"))
                    action.triggered.connect(lambda _, c=camera: self.page.reassign(self.row, c))
            menu.addAction("更换录像…", lambda: self.page.browse(self.camera, self.row))
            menu.addAction("移出试次", lambda: self.page.remove(self.row))
        return menu

    def open_original(self):
        path = self.recording.path
        try:
            if (path.is_file() and path.resolve() == path.absolute()
                    and QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))):
                return
        except OSError:
            pass
        self.page.problem(f"无法打开「{self.heading.text()}」原片，请检查文件和默认播放器。")

    def details(self):
        item = self.recording
        info = QMessageBox(self)
        info.setWindowTitle("录像来源")
        info.setTextFormat(Qt.PlainText)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info.setText(f"{self.page.title.text()}　·　{self.heading.text()}\n\n"
                     f"来源\n{item.origin or item.path}\n\n项目内\n{item.path}")
        if item.digest:
            info.setDetailedText("原片 SHA-256\n" + item.digest)
        folder = info.addButton("打开所在文件夹", QMessageBox.ActionRole)
        info.addButton("关闭", QMessageBox.RejectRole)
        info.exec()
        if info.clickedButton() == folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(item.path.parent)))

    def dragEnterEvent(self, event):
        if _can_copy(event):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        elif self.camera and isinstance(event.source(), _Preview) and event.source().tile is not self and (
            event.source().tile in self.page.tiles
        ):
            event.acceptProposedAction()
        if event.isAccepted():
            self.heading.setStyleSheet("color:#815018")

    def dragLeaveEvent(self, event):
        self.heading.setStyleSheet("")

    def dropEvent(self, event):
        self.heading.setStyleSheet("")
        if event.mimeData().hasUrls():
            self.page.drop_files(event, self.camera, self.row)
        elif isinstance(event.source(), _Preview) and event.source().tile in self.page.tiles:
            source = event.source().tile.row
            event.acceptProposedAction()
            def move():
                if self in self.page.tiles and self.isEnabled():
                    self.page.reassign(source, self.camera)
            QTimer.singleShot(0, self, move)


class VideoPage(QWidget):
    switch = Signal(object)
    add_trial = Signal()
    note_changed = Signal(str)
    renamed = Signal(str)
    preview_video = Signal()
    continue_analysis = Signal()
    save_requested = Signal(object, object, str)

    def __init__(self):
        super().__init__()
        self.tiles = []
        self.path = self.pending = None
        self.new_trial = btn("新增试次", self.add_trial.emit, "add", kind="flat")
        self.new_trial.setStyleSheet("QPushButton#flat{font-size:14px;padding:6px 4px}")
        self.rail = QListWidget()
        self.rail.setAccessibleName("试次和录像收齐情况")
        self.rail.setStyleSheet("QListWidget{background:white;border:none;padding:0;outline:0}")
        self.rail.setItemDelegate(_TrialRow(self.rail))
        self.rail.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rail.setMouseTracking(True)
        self.rail.currentItemChanged.connect(self._switch)
        side = col(self.new_trial, (self.rail, 1), gap=6)
        side.setFixedWidth(126)
        self.title = label("", "heading")
        self.title.setStyleSheet("QLabel#heading{font-size:20px}")
        self.rename = btn("", self._rename, "edit", kind="flat")
        self.rename.setFixedWidth(30)
        self.rename.setAccessibleName("修改试次名称")
        self.rename.setToolTip("修改试次名称")
        self.history = btn("历史", None, kind="flat")
        self.notes = btn("备注", self._note, "book", kind="flat")
        self.edit_clips = btn("分配录像", self.edit, kind="flat")
        self.issue = label("", "status", True)
        self.issue.setStyleSheet("QLabel#status{color:#815018;font-size:14px}")
        self.issue.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.issue.setMaximumHeight(64)
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 7, 0)
        self.grid.setHorizontalSpacing(18)
        self.grid.setVerticalSpacing(17)
        self.grid.setAlignment(Qt.AlignTop)
        area = QWidget()
        area.setLayout(self.grid)
        self.area = scroll(area)
        self.area.viewport().installEventFilter(self)
        self.area.verticalScrollBar().valueChanged.connect(self._load_visible)
        self.preview = btn("按帧预览", self.preview_video.emit, "play", kind="flat")
        self.next = btn("继续设置参数", self.continue_analysis.emit, "next", True)
        self.actions = box(self.preview, None, self.next)
        main = col(
            box(self.title, self.rename, None, self.edit_clips, self.history, self.notes, gap=4),
            self.issue, (self.area, 1), self.actions, gap=14,
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.addWidget(side)
        layout.addWidget(line(vertical=True))
        layout.addWidget(main, 1)
        self.set_trial(None, [])

    def _switch(self, current):
        if current and current.data(Qt.UserRole) != self.path:
            self.switch.emit(current.data(Qt.UserRole))

    def _rename(self):
        title, ok = QInputDialog.getText(self, "修改试次名称", "试次名称", text=self._title)
        if ok and title.strip() and title.strip() != self._title:
            self.renamed.emit(title.strip())

    def _note(self):
        text, ok = QInputDialog.getMultiLineText(self, "试次备注", self._title, self.note)
        if ok and text.strip() != self.note:
            self.note_changed.emit(text.strip())

    def set_note(self, note):
        self.note = note
        self.notes.setText("查看备注" if note else "备注")
        self.notes.setToolTip(note)

    def _set_history(self, history):
        if self.history.menu():
            self.history.menu().deleteLater()
        menu = QMenu(self.history)
        if self.sheet.retake_of:
            text = f"补拍自「{self.sheet.retake_of}」　{self.sheet.reason}"
            menu.addAction(text.replace("&", "&&")).setEnabled(False)
        if self.sheet.revision_of:
            text = f"修正自「{self.sheet.revision_of}」"
            menu.addAction(text.replace("&", "&&")).setEnabled(False)
        if not menu.isEmpty() and history:
            menu.addSeparator()
        for path, text in history:
            action = menu.addAction(text.replace("&", "&&"))
            action.triggered.connect(lambda _, p=path: self.switch.emit(p))
        self.history.setMenu(menu)
        self.history.setVisible(not menu.isEmpty())

    def set_trial(self, path: Path | None, entries: list[tuple[Path, str]], note="",
                  *, batch=False, protected=False, history=()):
        self.path, self.protected = path, protected
        self.pending = None
        self.sheet = TrialSheet()
        self.status = assess(self.sheet)
        self._title = dict(entries).get(path, path.name if path else "")
        self.title.setToolTip(self._title)
        self.title.setText(self.title.fontMetrics().elidedText(self._title, Qt.ElideMiddle, 210))
        self.set_note(note)
        self.issue.hide()
        self.editable = bool(path and not batch)
        readable = False
        self.notes.setVisible(self.editable)
        self.rename.setVisible(self.editable)
        self.new_trial.setVisible(self.editable)
        with QSignalBlocker(self.rail):
            self.rail.clear()
            for trial, title in entries:
                try:
                    sheet = read_sheet(trial)
                    status = inspect_sheet(trial, sheet)
                    summary = _summary(sheet, status)
                    explanation = "\n".join([title, status.summary, *status.issues])
                    if trial == path:
                        self.sheet, self.status = sheet, status
                        readable = True
                except (ValueError, OSError) as exc:
                    summary = "记录异常"
                    explanation = str(exc)
                    if trial == path:
                        self.problem(str(exc))
                        self.editable = False
                item = QListWidgetItem(f"{title}\n{summary}", self.rail)
                item.setData(Qt.UserRole, trial)
                item.setToolTip(explanation)
                if trial == path:
                    self.rail.setCurrentItem(item)
            if self.rail.currentItem():
                self.rail.scrollToItem(self.rail.currentItem())
        self._set_history(history)
        self.setAcceptDrops(self.editable)
        self.edit_clips.setVisible(self.editable and bool(self.sheet.recordings) and (
            not self.sheet.plan or any(not r.camera for r in self.sheet.recordings)
            or self.status != assess(self.sheet) or bool(self.status.conflicts)
        ))
        if self.status != assess(self.sheet) or self.status.conflicts:
            self.problem(self.status.issues[0])
        elif path and not self.sheet.plan and self.editable and self.issue.isHidden():
            self.issue.setText("未指定预期机位，无法判断是否收齐。")
            self.issue.setToolTip("")
            self.issue.setStyleSheet("QLabel#status{color:#62625b;font-size:14px}")
            self.issue.show()
        available = bool(readable and videos(path) and (not self.sheet.trial_id or self.status.ready))
        self.actions.setVisible(available)
        self._build_tiles()

    def _build_tiles(self):
        while self.grid.count():
            stale = self.grid.takeAt(0).widget()
            stale.hide()
            stale.deleteLater()
        self.tiles = []
        self.area.verticalScrollBar().setValue(0)
        if not self.path:
            return
        rows = self.sheet.recordings
        sources = [Path(r.origin or r.path) for r in rows]
        folders = {s.parent for s in sources}
        seen = set()
        slots = []
        for number in range(1, len(self.sheet.plan) + 1):
            row = next((i for i, r in enumerate(rows) if r.camera == number), None)
            if row is not None:
                seen.add(row)
            slots.append((number, row))
        slots.extend((r.camera, i) for i, r in enumerate(rows) if i not in seen)
        if not self.sheet.plan and self.editable and not rows:
            slots.append((0, None))
        for camera, row in slots:
            folder = ""
            if row is not None and sum(s.name == sources[row].name for s in sources) > 1:
                folder = folder_hint(sources[row].parent, folders)
            self.tiles.append(_Tile(self, camera, row, folder))
        self._columns = None
        self._fit_tiles()

    def _fit_tiles(self):
        if not self.tiles:
            return
        viewport = self.area.viewport()
        width = max(350, viewport.width() - 7)
        cols = min(len(self.tiles), 3 if len(self.tiles) > 4 and width > 850 else 2)
        height = min(370, max(150, round((width - 18 * (cols - 1)) / cols * .63)))
        if len(self.tiles) > cols:
            height = min(height, max(150, viewport.height() // 2 - 79))
        else:
            height = min(height, max(150, viewport.height() - 75))
        if self._columns != cols:
            self._columns = cols
            for col_index in range(3):
                self.grid.setColumnStretch(col_index, int(col_index < cols))
            for index, tile in enumerate(self.tiles):
                self.grid.addWidget(tile, index // cols, index % cols, Qt.AlignTop)
        for tile in self.tiles:
            tile.frame.setFixedHeight(height)
        QTimer.singleShot(0, self, self._load_visible)

    def eventFilter(self, target, event):
        if event.type() == QEvent.Resize and target == self.area.viewport():
            self._fit_tiles()
        return super().eventFilter(target, event)

    def _load_visible(self):
        if self.isVisible() and self.isEnabled():
            visible = self.area.viewport().rect().translated(0, self.area.verticalScrollBar().value())
            for tile in self.tiles:
                if tile.preview and visible.intersects(tile.geometry()):
                    tile.preview.load()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self, self._load_visible)

    def problem(self, text):
        text = f"{self._title}　{text}"
        self.issue.setText(text)
        self.issue.setToolTip(text)
        self.issue.setStyleSheet("QLabel#status{color:#815018;font-size:14px}")
        self.issue.show()

    def dragEnterEvent(self, event):
        if self.editable and _can_copy(event):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dropEvent(self, event):
        self.drop_files(event)

    def drop_files(self, event, camera=0, row=None):
        urls = event.mimeData().urls()
        if not self.editable or not _can_copy(event):
            return
        paths = [Path(url.toLocalFile()) for url in urls]
        event.setDropAction(Qt.CopyAction)
        event.accept()
        trial, sheet = self.path, self.sheet
        def when_released():
            if self.path == trial and self.sheet is sheet and self.isEnabled():
                self.add_files(paths, camera, row)
        QTimer.singleShot(0, self, when_released)

    def browse(self, camera=0, row=None):
        target = camera_name(self.sheet.plan, camera) if camera else "分配录像"
        names, _ = QFileDialog.getOpenFileNames(
            self, f"{self._title} · {target} · 选择同一次动作的录像", "",
            "视频 (*.mp4 *.mov *.m4v *.avi *.mkv *.webm *.wmv)",
        )
        if names:
            self.add_files([Path(p) for p in names], camera, row)

    def add_files(self, paths, camera=0, row=None):
        if not paths or not self.editable:
            return
        for path in paths:
            if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
                self.problem(f"无法添加 {path.name}，请选择本机录像文件。")
                return
        if len(paths) != 1 or (not camera and row is None):
            self.edit(paths=paths)
            return
        rows = list(self.sheet.recordings)
        new = Recording(paths[0], camera, str(paths[0]))
        if row is None:
            row = next((i for i, r in enumerate(rows) if r.camera == camera), None)
        if row is None:
            rows.append(new)
        else:
            rows[row] = new
        draft = replace(self.sheet, recordings=tuple(rows))
        if row is not None or self.protected or assess(draft).conflicts:
            self.edit(draft=draft)
            return
        if len(rows) > 1 and not confirm(
            self, "添加同次录像",
            f"请确认「{new.path.name}」与「{self._title}」已有录像是同一次动作。重新拍摄请新增试次。",
        ):
            return
        self._save(draft)

    def destinations(self, row):
        current = self.sheet.recordings[row].camera
        occupied = {r.camera for r in self.sheet.recordings}
        count = len(self.sheet.plan) or len(self.sheet.recordings)
        for camera in range(1, min(count, 99) + 1):
            if camera == current:
                continue
            target = camera_name(self.sheet.plan, camera)
            if camera in occupied:
                target = f"与{target}交换" if current else f"{target}（已占用）"
            yield camera, target

    def reassign(self, row, camera):
        if not self.editable or not 0 <= row < len(self.sheet.recordings):
            return
        rows = list(self.sheet.recordings)
        source = rows[row]
        if not camera or camera == source.camera:
            return
        destination = next((i for i, item in enumerate(rows) if item.camera == camera), None)
        if destination is not None:
            rows[destination] = replace(rows[destination], camera=source.camera)
        rows[row] = replace(source, camera=camera)
        draft = replace(self.sheet, recordings=tuple(rows))
        if self.protected or not source.camera or assess(draft).conflicts:
            self.edit(draft=draft)
        else:
            self._save(draft)

    def remove(self, row):
        if not self.editable:
            return
        rows = list(self.sheet.recordings)
        source = rows.pop(row)
        draft = replace(self.sheet, recordings=tuple(rows))
        if self.protected:
            self.edit(draft=draft)
        elif confirm(self, "移出试次", f"将「{Path(source.origin or source.path).name}」移出「{self._title}」，原片将归档。"):
            self._save(draft)

    def edit(self, *, draft=None, paths=(), name=""):
        if not self.editable:
            return
        if self.protected and not name:
            from .trial_group import safe_revision_name
            name = safe_revision_name(ProjectWorkspace(self.path.name))
        dialog = RecordingDialog(
            self, self.path, self.sheet, list(paths), title=self._title, draft=draft,
            protected=self.protected, revision_name=name,
        )
        if dialog.exec():
            self._save(dialog.result_sheet, dialog.target_name)
        dialog.deleteLater()

    def _save(self, draft, name=""):
        self.pending = draft, name
        self.save_requested.emit(self.sheet, draft, name)

    def retry(self):
        if self.pending:
            draft, name = self.pending
            self.pending = None
            self.edit(draft=draft, name=name)

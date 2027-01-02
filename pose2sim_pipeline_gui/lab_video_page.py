"""Video workspace. Only the desktop controller publishes an accepted draft."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QEvent, QMimeData, QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDrag, QPainter
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QLabel, QMenu,
    QSizePolicy, QVBoxLayout, QWidget,
)

from . import trial_recordings
from .lab_canvas import CameraView
from .lab_projects import videos
from .lab_recording_dialog import RecordingEditor, folder_hint
from .lab_ui import box, btn, combo, confirm, label, scroll, text_input
from .trial_recordings import Recording, TrialSheet, assess, camera_name, inspect_sheet, read_sheet
from .workspace import VIDEO_EXTENSIONS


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
    """Use the selected file or project-local copy. Never follow an origin string."""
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
        self.recording = page.display_sheet.recordings[row] if row is not None else None
        self.setAcceptDrops(self.editable)
        self.setMinimumWidth(160)
        self.add = self.more = self.preview = self.picker = None
        view = camera_name(page.sheet.plan, camera) if camera else ("待分配" if self.recording else "录像")
        self.heading = _Caption(view, "heading")
        self.caption = _Caption("", "muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        if page.editor:
            self.heading.setParent(self)
            self.heading.hide()
        else:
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
            location = f"\n项目内　{self.recording.path}" if source != self.recording.path else ""
            self.caption.setToolTip(f"来源　{source}{location}")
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
        if page.editor:
            self.picker = combo([])
            self.picker.setAccessibleName(f"第 {row + 1} 份录像的机位")
            self.picker.addItem("选择机位", 0)
            for index in range(1, page.editor.count + 1):
                self.picker.addItem(camera_name(page.sheet.plan, index), index)
            if camera > page.editor.count:
                self.picker.addItem(f"机位 {camera} · 请核对", camera)
            self.picker.currentIndexChanged.connect(self._choose)
            layout.addWidget(self.picker)
            self.update_assignment()

    def _choose(self):
        if self in self.page.tiles and self.page.editor:
            self.page.editor.choose(self.row, self.picker.currentData())

    def update_assignment(self):
        self.recording = self.page.editor.items[self.row]
        self.camera = self.recording.camera
        with QSignalBlocker(self.picker):
            self.picker.setCurrentIndex(self.picker.findData(self.camera))
        self.picker.setToolTip(self.picker.currentText())
        self.heading.setText(camera_name(self.page.sheet.plan, self.camera))
        self.more.setAccessibleName(f"{self.heading.text()}，录像操作")
        self.preview.setAccessibleName(f"{self.heading.text()}　{self.caption.text()}")

    def _menu(self):
        menu = QMenu(self.more)
        menu.addAction("播放原片", self.open_original)
        menu.addAction("查看来源", self.details)
        if self.editable:
            menu.addSeparator()
            destinations = [] if self.page.editor else list(self.page.destinations(self.row))
            if destinations:
                move = QMenu("调整机位" if self.camera else "分配机位", menu)
                # PySide ties a submenu returned by QAction.menu() to that wrapper.
                self.move_action = menu.addMenu(move)
                for camera, text in destinations:
                    action = move.addAction(text.replace("&", "&&"))
                    action.triggered.connect(lambda _, c=camera: self.page.reassign(self.row, c))
            menu.addAction("更换录像…", lambda: self.page.browse(self.camera, self.row))
            menu.addAction("移除录像", lambda: self.page.remove(self.row))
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
        text = f"{self.page._title}　·　{self.heading.text()}\n\n来源\n{item.origin or item.path}"
        if item.origin and item.origin != str(item.path):
            text += f"\n\n项目内\n{item.path}"
        if item.digest:
            text += "\n\n原片 SHA-256\n" + item.digest
        if confirm(self, "录像来源", text, "打开所在文件夹"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(item.path.parent)))

    def dragEnterEvent(self, event):
        if _can_copy(event):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        elif (self.camera or self.page.editor) and isinstance(event.source(), _Preview) and event.source().tile is not self and (
            event.source().tile in self.page.tiles
        ):
            event.acceptProposedAction()
        if event.isAccepted():
            self.caption.setStyleSheet("color:#815018")
            self.heading.setStyleSheet("color:#815018")

    def dragLeaveEvent(self, event):
        self.caption.setStyleSheet("")
        self.heading.setStyleSheet("")

    def dropEvent(self, event):
        self.caption.setStyleSheet("")
        self.heading.setStyleSheet("")
        if event.mimeData().hasUrls():
            self.page.drop_files(event, self.camera, self.row)
        elif isinstance(event.source(), _Preview) and event.source().tile in self.page.tiles:
            source = event.source().tile.row
            event.acceptProposedAction()
            def move():
                if self in self.page.tiles and self.isEnabled():
                    self.page.reassign(source, self.camera, self.row)
            QTimer.singleShot(0, self, move)


class VideoPage(QWidget):
    switch = Signal(object)
    note_changed = Signal(str)
    preview_video = Signal()
    continue_analysis = Signal()
    save_requested = Signal(object, object, str)

    def __init__(self):
        super().__init__()
        self.tiles = []
        self.path = self.pending = self.editor = self.archive_approval = None
        self.history = btn("历史", None, kind="flat")
        self.notes = btn("备注", self._note, "book", kind="flat")
        self.import_clips = btn("导入录像", self.browse, "add")
        self.edit_clips = btn("分配机位", self.edit)
        self.summary = _Caption("", "status")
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
        self.next = btn("进入分析", self.continue_analysis.emit, "next", True)
        self.timing = btn("视频同步", None, "tune")
        self.timing.setToolTip("查看同步依据、自动结果或手动调整。通常可直接进入分析。")
        self.timing_state = _Caption("", "status")
        self.timing.hide()
        self.timing_state.hide()
        self.actions = box(self.preview, (self.timing_state, 1), self.timing, self.next)
        self.layout_rows = QVBoxLayout(self)
        self.layout_rows.setContentsMargins(0, 0, 0, 0)
        self.layout_rows.setSpacing(13)
        self.layout_rows.addWidget(box(
            (self.summary, 1), self.history, self.notes, self.edit_clips, self.import_clips, gap=8,
        ))
        self.layout_rows.addWidget(self.issue)
        self.layout_rows.addWidget(self.area, 1)
        self.layout_rows.addWidget(self.actions)
        self.set_trial(None, [])

    def _note(self):
        text, ok = text_input(self, "项目备注", self._title, self.note, multiline=True)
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

    def set_trial(self, path: Path | None, entries: list[tuple[Path, str]], note="",
                  *, batch=False, protected=False, history=()):
        self._close_editor()
        self.path, self.protected = path, protected
        self.pending = None
        self.sheet = TrialSheet()
        self.status = assess(self.sheet)
        self._title = path.name if path else ""
        self.set_note(note)
        self.issue.hide()
        self.editable = bool(path and not batch)
        self.available = False
        if path:
            try:
                self.sheet = read_sheet(path)
                self.status = inspect_sheet(path, self.sheet)
                self.available = bool(videos(path) and (not self.sheet.trial_id or self.status.ready))
            except (ValueError, OSError) as exc:
                self.problem(str(exc))
                self.editable = False
        self._set_history(history)
        self.setAcceptDrops(self.editable)
        self._display()

    @property
    def display_sheet(self):
        return self.editor.result_sheet if self.editor else self.sheet

    def _display(self):
        editing = self.editor is not None
        self.notes.setVisible(self.editable and not editing)
        self.history.setVisible(not editing and not self.history.menu().isEmpty())
        self.import_clips.setVisible(self.editable)
        self.edit_clips.setVisible(self.editable and not editing and bool(self.sheet.recordings) and (
            not self.sheet.plan or any(not r.camera for r in self.sheet.recordings)
            or self.status != assess(self.sheet) or bool(self.status.conflicts)
        ))
        self.actions.setVisible(self.available and not editing)
        if not editing and (self.status != assess(self.sheet) or self.status.conflicts):
            self.problem(self.status.issues[0])
        self._summary()
        self._build_tiles()

    def _summary(self):
        sheet = self.display_sheet
        status = self.editor.status if self.editor else self.status
        if not self.path or not sheet.recordings:
            summary = ""
        elif status.conflicts or (not self.editor and self.status != assess(self.sheet)):
            summary = "请核对录像"
        elif not sheet.plan:
            summary = "未指定预期机位，无法判断是否收齐。"
        elif any(not item.camera for item in sheet.recordings):
            summary = f"待分配 {sum(not r.camera for r in sheet.recordings)} 份"
        elif status.complete:
            summary = "已收齐" if not self.editor else "已分配全部机位"
        else:
            taken = {r.camera for r in sheet.recordings}
            missing = [camera_name(sheet.plan, i) for i in range(1, len(sheet.plan) + 1) if i not in taken]
            summary = f"缺少{missing[0]}" if len(missing) == 1 else f"缺 {len(missing)} 路"
        self.summary.setText(summary)
        self.summary.setToolTip("\n".join((status.summary, *status.issues)))
        self.summary.setStyleSheet("color:#815018" if summary.startswith(("缺", "请核对")) else "")

    def _build_tiles(self):
        while self.grid.count():
            stale = self.grid.takeAt(0).widget()
            stale.hide()
            stale.deleteLater()
        self.tiles = []
        self.area.verticalScrollBar().setValue(0)
        if not self.path:
            return
        rows = self.display_sheet.recordings
        sources = [Path(r.origin or r.path) for r in rows]
        folders = {s.parent for s in sources}
        seen = set()
        slots = []
        plan = () if self.editor else self.sheet.plan
        for number in range(1, len(plan) + 1):
            row = next((i for i, r in enumerate(rows) if r.camera == number), None)
            if row is not None:
                seen.add(row)
            slots.append((number, row))
        slots.extend((r.camera, i) for i, r in enumerate(rows) if i not in seen)
        if not self.editor and not self.sheet.plan and self.editable and not rows:
            slots.append((0, None))
        for camera, row in slots:
            folder = ""
            if row is not None and (self.editor or sum(s.name == sources[row].name for s in sources) > 1):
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
        padding = 95 if self.editor else 75
        if len(self.tiles) > cols:
            height = min(height, max(150, viewport.height() // 2 - padding - 4))
        else:
            height = min(height, max(150, viewport.height() - padding))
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

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.EnabledChange and self.isEnabled():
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
        trial, sheet = self.path, self.display_sheet
        if self.editor or not camera:
            camera, row = 0, None

        def when_released():
            if self.path == trial and self.display_sheet is sheet and self.isEnabled():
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
        self.issue.hide()
        if len(paths) != 1 or (not camera and row is None):
            self.edit(paths=paths)
            return
        rows = list(self.display_sheet.recordings)
        new = Recording(paths[0], camera, str(paths[0]))
        if row is None:
            row = next((i for i, r in enumerate(rows) if r.camera == camera), None)
        if row is None:
            rows.append(new)
        else:
            rows[row] = new
        draft = replace(self.sheet, recordings=tuple(rows))
        if self.editor or row is not None or self.protected or assess(draft).conflicts:
            self.edit(draft=draft)
            return
        if len(rows) > 1 and not confirm(
            self, "补充录像",
            f"「{new.path.name}」和「{self._title}」已有录像是否来自同一次拍摄？", "确认添加",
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

    def reassign(self, row, camera, destination=None):
        if not self.editable or not 0 <= row < len(self.display_sheet.recordings):
            return
        rows = list(self.display_sheet.recordings)
        source = rows[row]
        if (not camera and not self.editor) or camera == source.camera:
            return
        if destination is None:
            destination = next((i for i, item in enumerate(rows) if item.camera == camera), None)
        if destination is not None:
            rows[destination] = replace(rows[destination], camera=source.camera)
        rows[row] = replace(source, camera=camera)
        if self.editor:
            self.editor.set_items(rows, new_previews=False)
            return
        draft = replace(self.sheet, recordings=tuple(rows))
        if not source.camera or assess(draft).conflicts:
            self.edit(draft=draft)
            return
        action = "交换" if destination is not None else "调整"
        if self._confirm_change(draft, action + "机位", action + "并保存"):
            self._save(draft)

    def remove(self, row):
        if not self.editable:
            return
        rows = list(self.display_sheet.recordings)
        source = rows.pop(row)
        if self.editor:
            self.editor.set_items(rows)
            return
        draft = replace(self.sheet, recordings=tuple(rows))
        filename = Path(source.origin or source.path).name
        if self._confirm_change(draft, "移除录像", "移除", filename):
            self._save(draft)

    def edit(self, *, draft=None, paths=()):
        if not self.editable:
            return
        self.issue.hide()
        rows = list((draft or self.display_sheet).recordings)
        rows.extend(Recording(path=p, origin=str(p)) for p in paths)
        if self.editor:
            self.editor.set_items(rows)
            return
        draft = replace(self.sheet, recordings=tuple(rows))
        self.editor = RecordingEditor(
            self.sheet, draft, protected=self.protected, repair=self.status != assess(self.sheet),
        )
        self.editor.changed.connect(self._refresh_editor)
        self.editor.cancel.clicked.connect(self._cancel)
        self.editor.save.clicked.connect(self._accept)
        self.layout_rows.addWidget(self.editor)
        self._display()

    def _refresh_editor(self, new_previews):
        self.issue.hide()
        self._summary()
        if new_previews:
            self._build_tiles()
        else:
            for tile in self.tiles:
                tile.update_assignment()

    def _close_editor(self):
        if self.editor:
            self.layout_rows.removeWidget(self.editor)
            self.editor.hide()
            self.editor.deleteLater()
            self.editor = None

    def _cancel(self):
        self._close_editor()
        self.issue.hide()
        self._display()

    def allow_leave(self):
        if self.editor:
            if self.editor.dirty and not confirm(
                self, "录像尚未保存", "离开将放弃这次分配，原录像保持不变。", "放弃修改",
            ):
                return False
            self._cancel()
        return True

    def _confirm_change(self, draft, title, action, removed=""):
        """Check protected inputs on commit only, never during preview or assignment."""
        try:
            archive = self.protected and not trial_recordings.keeps_inputs(self.path, self.sheet, draft)
        except (OSError, ValueError) as exc:
            self.problem(f"无法核对原录像，请检查文件后重试。{exc}")
            return False
        if removed:
            text = f"从「{self._title}」移除「{removed}」？"
            if not self.protected:
                text += "原片将归档。"
        elif archive:
            text = f"保存「{self._title}」的录像更改？"
        else:
            return True
        if archive:
            text += "原录像和已有结果将保留在历史中。请核对校准后重新分析。"
        approved = confirm(self, title, text, action)
        if approved and archive:
            self.archive_approval = draft
        return approved

    def _accept(self):
        if not self.editor.validate():
            return
        draft = self.editor.result_sheet
        if not self._confirm_change(draft, "更改录像", "保存更改"):
            return
        self._cancel()
        self._save(draft)

    def _save(self, draft):
        self.pending = draft
        try:
            self.save_requested.emit(self.sheet, draft, "")
        finally:
            self.archive_approval = None

    def retry(self):
        if self.pending:
            draft, self.pending = self.pending, None
            self.edit(draft=draft)

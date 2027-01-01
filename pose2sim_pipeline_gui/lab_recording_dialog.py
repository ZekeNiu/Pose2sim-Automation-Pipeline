"""Review a single take. Only the caller publishes the accepted draft."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QPlainTextEdit, QPushButton, QTableWidgetItem, QVBoxLayout,
)

from .lab_canvas import CameraView
from .lab_results import grid
from .lab_ui import box, btn, check, col, combo, edit, label, line, note
from .trial_recordings import Recording, TrialSheet, assess, camera_name


def folder_hint(folder, folders):
    """Show enough of a shared DCIM or Camera suffix to tell devices apart."""
    depth = 1
    while depth < len(folder.parts) and any(
        other != folder and other.parts[-depth:] == folder.parts[-depth:] for other in folders
    ):
        depth += 1
    return str(Path(*folder.parts[-depth:]))


def _details():
    details = QPlainTextEdit()
    details.setReadOnly(True)
    details.setFixedHeight(65)
    details.setStyleSheet("QPlainTextEdit{background:white;border:0;padding:0;color:#565650;font-size:13px}")
    return details


class RecordingDialog(QDialog):
    def __init__(
        self, parent, trial: Path, sheet: TrialSheet, paths: list[Path], *,
        protected=False, draft=None, title="", revision_name="",
    ):
        super().__init__(parent)
        self.setWindowTitle("分配录像")
        self.resize(940, 600)
        self.setMinimumSize(760, 500)
        self.original = sheet
        self.items = list((draft or sheet).recordings)
        self.protected = protected
        self.target_name = ""
        self.labels = sheet.plan
        self.table = grid(["录像", "来源文件夹", "对应机位"], [0, 0, 184])
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.setAccessibleName("录像与机位")
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.currentCellChanged.connect(self._preview)
        self.preview = CameraView()
        self.location = _details()
        self.location.setWordWrapMode(QTextOption.WrapAnywhere)
        self.location.setAccessibleName("选中录像的来源和保存位置")
        self.location.hide()
        self.source = btn("查看来源", None, kind="flat")
        self.source.setCheckable(True)
        self.source.toggled.connect(self.location.setVisible)
        self.source.toggled.connect(lambda visible: self.source.setText("收起来源" if visible else "查看来源"))
        self.summary = label("", "heading")
        self.issues = _details()
        self.issues.setAccessibleName("机位核对结果")
        self.order = btn("按顺序分配", self._assign)
        self.order.setToolTip("将待确认的录像从上到下依次分配给空缺的机位，保留已选机位。")
        self.remove = btn("移除所选", self._remove)
        self.remove.setToolTip("只从本次列表移除，保留原文件。")
        self.same_take = check("已确认这些录像属于同一次动作")
        self.save = btn("", self.accept, primary=True)
        heading = label("", "heading")
        heading.setToolTip(title or trial.name)
        heading.ensurePolished()
        heading.setText(heading.fontMetrics().elidedText(title or trial.name, Qt.ElideMiddle, 250))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(box((heading, 1), self.summary))
        layout.addWidget(box(btn("添加录像", self._browse, "add"), self.order, None, self.source, self.remove))
        layout.addWidget(box((self.table, 3), (col((self.preview, 1), self.location), 2), gap=18), 1)
        layout.addWidget(self.issues)
        layout.addWidget(line())
        if protected:
            self.name = edit(revision_name or trial.name[:76] + "_修正")
            self.name.setAccessibleName("修正版名称")
            self.name.textChanged.connect(self._update)
            layout.addWidget(box(label("修正版名称"), (self.name, 1), note("另存修正版，原试次和已有结果保留。")))
        layout.addWidget(box(self.same_take, None, btn("取消", self.reject), self.save))
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.same_take.toggled.connect(self._update)
        self._add(paths)

    def _browse(self):
        names, _ = QFileDialog.getOpenFileNames(
            self, "添加同一次动作的录像", "", "视频 (*.mp4 *.mov *.m4v *.avi *.mkv *.webm *.wmv)"
        )
        if names:
            self._add([Path(name) for name in names])

    def _add(self, paths):
        start = len(self.items) if paths else 0
        self.items.extend(Recording(path=p, origin=str(p)) for p in paths)
        self._populate(start)

    def _remove(self):
        selected = self.table.currentRow()
        if selected >= 0:
            del self.items[selected]
            self._populate(min(selected, len(self.items) - 1))

    def _populate(self, selected):
        self.missing = []
        sources = [Path(item.origin or item.path) for item in self.items]
        folders = {p.parent for p in sources}
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
            self.table.setRowCount(len(self.items))
            for row, (item, source) in enumerate(zip(self.items, sources)):
                try:
                    present = item.path.is_file()
                except OSError:
                    present = False
                if not present:
                    self.missing.append(f"第 {row + 1} 行找不到 {item.path.name}，请移除该行并重新添加原片。")
                for column, value in enumerate((source.name, folder_hint(source.parent, folders))):
                    cell = QTableWidgetItem(value)
                    cell.setToolTip(str(source))
                    self.table.setItem(row, column, cell)
                picker = combo([])
                picker.setAccessibleName(f"第 {row + 1} 份录像的机位")
                picker.currentIndexChanged.connect(lambda _, i=row: self._choose(i))
                self.table.setCellWidget(row, 2, picker)
            if self.items:
                self.table.setCurrentCell(selected, 0)
        self._preview(self.table.currentRow())
        self._refresh_choices()

    def _preview(self, row):
        self.remove.setEnabled(row >= 0)
        self.source.setEnabled(row >= 0)
        if row < 0:
            self.preview.show_frame("添加录像后可查看首帧", None)
            self.location.clear()
            return
        import cv2

        item = self.items[row]
        details = f"来源　{item.origin or item.path}"
        if item.origin and item.origin != str(item.path):
            details += f"\n项目内　{item.path}"
        self.location.setPlainText(details)
        image = None
        try:
            if item.path.is_file():
                cap = cv2.VideoCapture(str(item.path))
                try:
                    _, image = cap.read()
                finally:
                    cap.release()
        except (OSError, cv2.error):
            pass
        self.preview.show_frame("首帧" if image is not None else "无法预览首帧，请核对源文件", image)

    def _refresh_choices(self):
        count = min(len(self.labels) or len(self.items), 99)
        for row, item in enumerate(self.items):
            picker = self.table.cellWidget(row, 2)
            with QSignalBlocker(picker):
                picker.clear()
                for index in range(count + 1):
                    picker.addItem(camera_name(self.labels, index), index)
                if item.camera > count:
                    picker.addItem(f"机位 {item.camera} · 请核对", item.camera)
                picker.setCurrentIndex(picker.findData(item.camera))
                picker.setToolTip(picker.currentText())
        occupied = {r.camera for r in self.items}
        self.available = [index for index in range(1, count + 1) if index not in occupied]
        self.order.setEnabled(0 in occupied and bool(self.available))
        self.same_take.setChecked(False)
        self._update()

    def _choose(self, row):
        self.table.setCurrentCell(row, 0)
        self.items[row] = replace(self.items[row], camera=self.table.cellWidget(row, 2).currentData())
        self._refresh_choices()

    def _assign(self):
        free = iter(self.available)
        self.items = [item if item.camera else replace(item, camera=next(free, 0)) for item in self.items]
        self._refresh_choices()

    def _update(self):
        self.result_sheet = replace(self.original, plan=self.labels, recordings=tuple(self.items))
        status = assess(self.result_sheet)
        summary = f"已分配 {len(self.items)}/{len(self.labels)}" if status.complete else status.summary
        self.summary.setText(summary)
        # The table already identifies every unassigned clip. Do not report its
        # possible destination as missing until the operator finishes mapping.
        pending = any(not item.camera for item in self.items)
        if status.conflicts:
            messages = list(status.conflicts)
        elif pending:
            messages = ["请选择对应机位。暂时无法判断的录像可先暂存。"]
        elif not self.labels and status.ready:
            messages = []
        else:
            messages = list(status.issues)
        if not self.protected and {r.path for r in self.original.recordings} - {r.path for r in self.items}:
            messages.insert(0, "保存后，原有记录和仍在项目中的原片将归档。")
        if self.missing:
            self.summary.setText("原片缺失 · 请核对")
            messages = self.missing + messages
        self.issues.setFixedHeight(65 if len(messages) > 1 or any(len(m) > 48 for m in messages) else 32)
        self.issues.setPlainText("\n".join(dict.fromkeys(messages)))
        self.issues.setVisible(bool(messages))
        self.same_take.setVisible(bool(self.items))
        action = "导入录像" if status.ready else "暂存录像" if self.items else "移除录像"
        self.save.setText("另存修正版" if self.protected else action)
        self.save.setEnabled(
            bool(self.items or self.original.recordings) and not status.conflicts and not self.missing
            and (not self.items or self.same_take.isChecked())
            and (not self.protected or bool(self.name.text().strip()))
        )

    def accept(self):
        if self.save.isEnabled():
            self.target_name = self.name.text().strip() if self.protected else ""
            super().accept()

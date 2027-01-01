"""Assignment draft and its action bar, embedded in the video workspace."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .lab_ui import box, btn, check, label, line
from .trial_recordings import TrialSheet, assess, camera_name


def folder_hint(folder, folders):
    """Show enough of a shared DCIM or Camera suffix to tell devices apart."""
    depth = 1
    while depth < len(folder.parts) and any(
        other != folder and other.parts[-depth:] == folder.parts[-depth:] for other in folders
    ):
        depth += 1
    return str(Path(*folder.parts[-depth:]))


class RecordingEditor(QWidget):
    """Collect choices without publishing changes until explicitly submitted."""

    changed = Signal(bool)  # A change in clip membership also requires new previews.

    def __init__(self, original: TrialSheet, draft: TrialSheet, *, protected=False, repair=False):
        super().__init__()
        self.original = original
        self.protected = protected
        self.repair = repair
        self.result_sheet = draft
        self.order = btn("按顺序分配", self._assign, kind="flat")
        self.order.setToolTip("按画面排列顺序将待分配的录像填入空缺机位，保留已选机位。")
        self.issues = label("", "status", True)
        self.issues.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.issues.setAccessibleName("机位核对结果")
        self.same_take = check("确认属于同一次拍摄")
        self.save = btn("", None, primary=True)
        self.cancel = btn("取消", None)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        layout.addWidget(self.issues)
        layout.addWidget(line())
        layout.addWidget(box(self.same_take, None, self.order, self.cancel, self.save))
        self.same_take.toggled.connect(self._update)
        self.set_items(draft.recordings)

    @property
    def items(self):
        return self.result_sheet.recordings

    @property
    def dirty(self):
        return self.result_sheet != self.original

    def set_items(self, items, *, new_previews=True):
        self.result_sheet = replace(self.result_sheet, recordings=tuple(items))
        self.count = min(len(self.original.plan) or len(self.items), 99)
        occupied = {r.camera for r in self.items}
        self.available = [i for i in range(1, self.count + 1) if i not in occupied]
        self.order.setVisible(len(self.items) > 1 and 0 in occupied and bool(self.available))
        self.same_take.setVisible(len(self.items) > 1)
        self.same_take.setChecked(False)
        self._update()
        self.changed.emit(new_previews)

    def choose(self, row, camera):
        items = list(self.items)
        items[row] = replace(items[row], camera=camera)
        self.set_items(items, new_previews=False)

    def _assign(self):
        free = iter(self.available)
        self.set_items(
            [item if item.camera else replace(item, camera=next(free, 0)) for item in self.items],
            new_previews=False,
        )

    def _update(self):
        self.status = assess(self.result_sheet)
        problem = next(iter(self.status.conflicts), "")
        for item in self.items:
            try:
                if item.path.is_file():
                    continue
            except OSError:
                pass
            view = camera_name(self.original.plan, item.camera)
            problem = f"{view}的「{item.path.name}」缺失，请更换或移除这份录像。"
            break

        rows = self.items
        removed = {r.path for r in self.original.recordings} - {r.path for r in rows}
        message = problem
        if not problem:
            if self.protected and (self.dirty or self.repair):
                message = "原录像和已有结果将保留在历史中。重新分析前请核对校准。"
            elif removed:
                message = "保存后，移出的原片将归档。"
            elif rows and all(item.camera for item in rows) and not self.status.ready:
                message = self.status.issues[0]
        self.issues.setStyleSheet("color:#815018" if problem else "")
        self.issues.setText(message)
        self.issues.setToolTip(message)
        self.issues.setVisible(bool(message))
        action = "确认分配" if self.status.ready else "暂存录像" if rows else "移除录像"
        self.save.setText(action)
        self.save.setEnabled(
            bool(rows or self.original.recordings) and (self.dirty or self.repair) and not problem
            and (len(rows) < 2 or self.same_take.isChecked())
        )

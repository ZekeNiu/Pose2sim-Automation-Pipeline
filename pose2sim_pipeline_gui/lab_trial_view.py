"""Trial overview and desktop actions for offline recordings."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QListWidgetItem, QMenu, QVBoxLayout

from .lab_ui import box, btn, edit, form, label, note
from .lab_recording_dialog import RecordingDialog, folder_hint
from .trial_recordings import (
    RECORD, camera_name, create_retake, inspect_sheet, protected, read_sheet, save_sheet,
)


def populate_projects(picker, projects):
    """Display per-trial status without opening any video decoders."""
    picker.clear()
    sheets = {}
    for path in projects:
        name = path.name
        try:
            if (path / RECORD).exists():
                sheet = read_sheet(path)
                sheets[name] = sheet
                result = inspect_sheet(path, sheet)
                summary = result.summary
                if sheet.retake_of:
                    summary = "补拍 · " + summary
                if sheet.revision_of:
                    summary = "修正 · " + summary
            else:
                summary = "未指定计划机位"
        except (OSError, ValueError):
            summary = "录像记录异常"
        item = QListWidgetItem(f"{name}\n{summary}", picker)
        item.setData(Qt.UserRole, name)
        item.setToolTip(f"{name}\n{summary}")
    return sheets


def show_trial(host):
    trial = host.trial
    host.related.setVisible(False)
    host.recordings_ready = True
    host.has_originals = False
    host.recording_status.setToolTip("")
    host.files.setToolTip("")
    host.recording_previews = []
    try:
        sheet = read_sheet(trial)
        status = inspect_sheet(trial, sheet)
    except (ValueError, OSError) as exc:
        host.files.setPlainText(str(exc))
        host.recording_status.setText("录像记录异常 · 请核对")
        host.recording_status.setToolTip(str(exc))
        host.recordings_ready = False
        return []
    host.has_originals = bool(sheet.recordings)
    host.recordings_ready = not sheet.trial_id or status.ready
    host.recording_status.setText(status.summary)
    host.recording_status.setToolTip("\n".join(status.issues))
    relations = []
    related = {}
    if sheet.retake_of:
        parent = sheet.retake_of
        if sheet.retake_id and getattr(host.sheets.get(parent), "trial_id", None) != sheet.retake_id:
            candidates = [name for name, s in host.sheets.items() if s.trial_id == sheet.retake_id and not s.revision_of]
            parent = candidates[0] if len(candidates) == 1 else ""
        if parent in host.project_names:
            related[parent] = "原试次"
        relations.append(f"补拍自「{parent or sheet.retake_of}」"
                         + ("" if parent in related else "（未找到原试次）") + f"　原因　{sheet.reason}")
    if sheet.revision_of:
        relations.append(f"修正自「{sheet.revision_of}」")
        if sheet.revision_of in host.project_names:
            related[sheet.revision_of] = "修正前"
    if not host.batch:
        for name, child in host.sheets.items():
            by_id = (child.retake_id and child.retake_id == sheet.trial_id
                     and child.retake_of not in host.project_names and not sheet.revision_of)
            if by_id or (child.retake_of == trial.name and (not child.retake_id or child.retake_id == sheet.trial_id)):
                related[name] = "补拍修正版" if child.revision_of else "补拍"
            elif child.revision_of == trial.name:
                related[name] = "修正版"
    if related:
        host.related.setVisible(True)
        menu = QMenu(host.related)
        for name, relation in related.items():
            child = host.sheets.get(name)
            reason = f"　{child.reason}" if relation.startswith("补拍") and child else ""
            action = menu.addAction(f"{relation}　{name}{reason}".replace("&", "&&"))
            action.triggered.connect(lambda _, value=name: host.choose_name(value))
        if host.related.menu():
            host.related.menu().deleteLater()
        host.related.setMenu(menu)
        host.related.setText(f"关联试次（{len(related)}）")
    details = [*relations, *status.issues]
    sources = [Path(row.origin or row.path) for row in sheet.recordings]
    folders = {p.parent for p in sources}
    for row, source in zip(sheet.recordings, sources):
        view = camera_name(sheet.plan, row.camera)
        folder = folder_hint(source.parent, folders)
        details.append(f"{view}　{folder} / {source.name}　→　{row.path.relative_to(trial)}")
    if sheet.trial_id:
        for row in sorted(sheet.recordings, key=lambda r: r.camera or 100):
            view = camera_name(sheet.plan, row.camera)
            if row.path.is_file():
                host.recording_previews.append((view, row.path))
    host.files.setToolTip("\n".join(str(p) for p in sources))
    host.files.setPlainText("\n".join(details))
    return relations


def retake(host):
    w = host.need()
    dialog = QDialog(host)
    dialog.setWindowTitle("新建补拍")
    name = edit(w.name[:61] + "_补拍_" + datetime.now().strftime("%m%d_%H%M%S"))
    reason = edit("", "如侧面漏拍、动作中断")
    save = btn("新建补拍", dialog.accept, primary=True)
    save.setEnabled(False)

    def validate():
        save.setEnabled(bool(name.text().strip() and reason.text().strip()))

    name.textChanged.connect(validate)
    reason.textChanged.connect(validate)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(16)
    layout.addWidget(label(f"原试次　{w.name}", "heading", True))
    layout.addWidget(form(("试次名称", name), ("补拍原因", reason)))
    layout.addWidget(note("沿用机位计划和分析设置。请为这次动作单独导入所有录像，并重新核对相机参数。"))
    layout.addWidget(box(None, btn("取消", dialog.reject), save))
    dialog.resize(500, dialog.sizeHint().height())
    reason.setFocus()
    if dialog.exec():
        title, why = name.text().strip(), reason.text().strip()

        def done(target):
            host.choose_name(target.name)
            host.go(3)
            host.video_buttons[0].click()
            host.message(f"已为「{w.name}」新建补拍，请导入本次动作的各路录像。")

        host.run_task(lambda log: create_retake(w, title, why), done)
    dialog.deleteLater()


def review_recordings(host, paths=()):
    w = host.need()
    if host.batch:
        raise ValueError("请单独导入要修正的试次，保留批处理项目的目录和结果。")
    original = read_sheet(w.project_dir)
    dialog = RecordingDialog(host, w.project_dir, original, list(paths), protected=protected(w, original))

    def edit_draft():
        if not dialog.exec():
            dialog.deleteLater()
            return
        draft, name = dialog.result_sheet, dialog.target_name

        def work(log):
            log(f"正在核对「{w.name}」的原片并准备工作录像…")
            return save_sheet(w, draft, target_name=name, original=original)

        def done(target):
            if target.name != w.name:
                host.choose_name(target.name)
            else:
                # Do not lose unsaved setup or calibration settings on import.
                host.refresh_picker()
                status = w.status()
                host.description.setText(status.kind + "　 ·　 " + status.recommended_action)
                host.analysis_status.setText("\n".join(status.summary_lines()))
                host.change_trial()
            host.go(3)
            host.video_buttons[0].click()
            host.message(f"已保存「{target.name}」　{host.recording_status.text()}")

        def finish():
            if host.failure:
                edit_draft()
            else:
                dialog.deleteLater()

        host.run_task(work, done, finally_=finish)

    edit_draft()

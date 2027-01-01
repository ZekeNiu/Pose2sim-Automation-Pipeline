"""Desktop navigation and the boundary between a project and an individual take."""
from __future__ import annotations

from dataclasses import replace
from enum import IntEnum
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QDialog, QInputDialog, QListWidget, QListWidgetItem, QMenu, QMessageBox, QVBoxLayout

from . import paths, trial_group as group
from .lab_projects import copy_project, trial_dirs, videos
from .lab_ui import box, btn, col, confirm, form, icon, label, line, note
from .trial_recordings import RECORD, inspect_sheet, protected, read_sheet, save_sheet
from .workspace import list_projects


def display_views(trial, count):
    from .trial_recordings import view_names, view_name

    try:
        plan = view_names(trial) if trial else ()
    except (ValueError, OSError):
        plan = ()
    return [view_name(plan, n + 1) for n in range(count)]


class Page(IntEnum):
    ENVIRONMENT, PROJECT, LAYOUT, CALIBRATION, VIDEO, PARAMETERS, ANALYSIS, RESULTS = range(8)


def related_trials(trial, sheet):
    """Read 0.10 links, retaining the old parent ID check even after a rename."""
    rows = {}
    for folder in trial.parent.iterdir():
        if not (folder / RECORD).is_file():
            continue
        try:
            rows[folder.name] = read_sheet(folder)
        except (ValueError, OSError):
            continue
    links = {}
    if sheet.retake_of:
        parent = sheet.retake_of
        if sheet.retake_id and getattr(rows.get(parent), "trial_id", None) != sheet.retake_id:
            matches = [name for name, other in rows.items()
                       if other.trial_id == sheet.retake_id and not other.revision_of]
            parent = matches[0] if len(matches) == 1 else ""
        if parent and (trial.parent / parent).is_dir() and Path(parent).name == parent and parent not in (".", ".."):
            links[parent] = "原试次"
    if sheet.revision_of and Path(sheet.revision_of).name == sheet.revision_of and sheet.revision_of != "..":
        if (trial.parent / sheet.revision_of).is_dir():
            links[sheet.revision_of] = "修正前"
    for name, other in rows.items():
        if other.retake_of == trial.name and (not other.retake_id or other.retake_id == sheet.trial_id):
            links[name] = f"补拍　{other.reason}"
        elif (other.retake_id and other.retake_id == sheet.trial_id and not sheet.revision_of
              and other.retake_of not in rows):
            links[name] = f"补拍　{other.reason}"
        elif other.revision_of == trial.name:
            links[name] = "修正版"
    return tuple((trial.parent / name, f"{relation}　{name}") for name, relation in links.items())


def choice(parent, title, description, accept, alternate):
    box = QMessageBox(QMessageBox.Question, title, description, parent=parent)
    box.setTextFormat(Qt.PlainText)
    yes = box.addButton(accept, QMessageBox.AcceptRole)
    other = box.addButton(alternate, QMessageBox.ActionRole)
    box.addButton("取消", QMessageBox.RejectRole)
    box.exec()
    return {yes: 1, other: 2}.get(box.clickedButton(), 0)


class TrialFlow:
    def project_page(self):
        self.list = QListWidget()
        self.list.setAccessibleName("项目文件")
        self.list.setStyleSheet(
            "QListWidget{border:0;background:white;padding:0;} "
            "QListWidget::item{height:52px;border-radius:7px;padding-left:10px;} "
            "QListWidget::item:selected{background:#eeeee9;color:#171714;} "
            "QListWidget::item:hover:!selected{background:#f7f7f5;}"
        )
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.project_menu)
        self.list.itemClicked.connect(self.select_project)
        self.list.itemActivated.connect(lambda item: self.open_project(item.data(Qt.UserRole)))
        self.open_project_btn = btn("打开项目", self.open_selected, "folder")
        self.list.currentRowChanged.connect(lambda row: self.open_project_btn.setEnabled(row >= 0))
        self.empty = label("还没有项目。新建一个项目，或导入已有项目。", "status")
        return col(
            box(label("本机项目", "heading"), None, btn("载入示例", self.demo, kind="flat"),
                btn("导入项目", self.import_project, "folder"), btn("新建项目", self.create, "add", True)),
            line(), self.empty, (self.list, 1), box(None, self.open_project_btn), gap=15,
        )

    def project_menu(self, pos):
        item = self.list.itemAt(pos)
        if not item:
            return
        source = item.data(Qt.UserRole)
        menu = QMenu(self.list)
        copy = menu.addAction("另存项目副本…")
        selected = menu.exec(self.list.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if selected != copy:
            return
        name, ok = QInputDialog.getText(self, "另存项目副本", "副本名称", text=source[:74] + "_副本")
        if ok:
            self.run_task(lambda log: copy_project(name, paths.PROJECTS_DIR / source),
                          lambda target: self.open_project(target.name))

    def refresh_picker(self):
        names = group.project_roots(list_projects())
        names.sort(key=lambda name: (paths.PROJECTS_DIR / name).stat().st_mtime, reverse=True)
        self.list.clear()
        self.empty.setVisible(not names)
        self.open_project_btn.setEnabled(False)
        self.current_project = group.group_title(self.workspace) if self.workspace else ""
        for name in names:
            item = QListWidgetItem(icon("folder"), name, self.list)
            item.setData(Qt.UserRole, name)
            item.setToolTip(str(paths.PROJECTS_DIR / name))
            if name == self.current_project:
                self.list.setCurrentItem(item)

    def select_project(self, item):
        name = item.data(Qt.UserRole)
        if name != self.current_project:
            self.choose_name(name)

    def open_selected(self):
        item = self.list.currentItem()
        if item:
            self.open_project(item.data(Qt.UserRole))

    def open_project(self, name):
        self.confirmed_calibration = None
        if not self.workspace or self.current_project != name:
            self.choose_name(name)
        if self.batch or self.has_recordings or self.report_available or self.has_results or len(self.entries) > 1:
            if self.has_recordings or self.batch or len(self.entries) > 1:
                self.open_video()
            else:
                self.go(Page.RESULTS)
        else:
            self.go(Page.LAYOUT)

    def load_members(self):
        w = self.workspace
        if self.batch:
            self.entries = [(path, path.name) for path in trial_dirs(w.project_dir)]
        else:
            self.entries = [(m.project_dir, group.info(m).title) for m in group.list_group(w)]
        with QSignalBlocker(self.trials):
            self.trials.clear()
            for path, title in self.entries:
                self.trials.addItem(title, str(path))
            self.trials.setCurrentIndex(max(0, self.trials.findData(str(w.project_dir))))
        self.cameras.setCurrentIndex(0)
        self.devices_btn.setText("连接设备")

    def show_member(self):
        w = self.workspace
        path = self.trial
        member = group.info(w)
        self.report_available = bool((self.batch and (w.output_dir / "index.html").is_file()) or
                                     any(p.parent.name == "reports" and "forcepose" not in p.parts
                                         for p in w.output_dir.rglob("*.html")))
        self.has_results = bool(next((path / "kinematics").glob("*.mot"), None)
                                or next((path / "pose-3d").glob("*.trc"), None))
        history = ()
        self.has_recordings = bool(videos(path))
        self.recordings_ready = False
        safe = False
        plan = ()
        try:
            sheet = read_sheet(path)
            plan = sheet.plan
            self.has_recordings |= bool(sheet.recordings)
            self.recordings_ready = not sheet.trial_id or inspect_sheet(path, sheet).ready
            safe = not self.batch and not protected(w, sheet)
            if not self.batch:
                history = related_trials(path, sheet)
        except (ValueError, OSError) as exc:
            self.message(exc)
        self.video.set_trial(path, self.entries, member.note, batch=self.batch, protected=not safe, history=history)
        self.video.next.setText("前往校准" if self.needs_calibration() else "继续设置参数")
        order = "　→　".join(plan)
        self.device_order.setToolTip(order)
        self.device_order.setText(self.device_order.fontMetrics().elidedText(order, Qt.ElideRight, 700))
        self.device_order.setVisible(bool(plan))
        self.can_move = self.has_recordings or w.status().has_calibration_toml
        layout = member.layout
        if not plan and not layout and (self.has_recordings or self.has_results or self.can_move or len(self.entries) > 1):
            layout = {"mode": "import", "scope": "static", "cameras": []}
        self.placement.set_layout(layout, () if layout and layout["mode"] == "capture" else plan)
        self.initial_layout = self.placement.value()
        self.new_layout = not layout and not plan and safe
        self.layout_dirty = False
        self.change_setup.setVisible(self.pages.currentIndex() == Page.CALIBRATION and not self.batch and self.can_move)

    def switch_member(self, path):
        path = Path(path)
        index = self.trials.findData(str(path))
        if index >= 0:
            self.trials.setCurrentIndex(index)
        elif not self.batch and path.parent == self.workspace.project_dir.parent:
            self.choose_name(path.name)

    def update_note(self, text):
        group.save_note(self.need(), text)
        self.video.set_note(text)
        self.message("备注已保存。")

    def rename_trial(self, title):
        w = self.need()
        group.save_note(w, group.info(w).note, title=title)
        self.load_members()
        self.show_member()

    def layout_edited(self):
        self.layout_dirty = True

    def continue_layout(self):
        data = self.placement.value()
        self.go(Page.VIDEO if data["mode"] == "import" or len(data["cameras"]) <= 1 else Page.CALIBRATION)

    def advance(self, step):
        i = self.pages.currentIndex()
        if i == Page.PROJECT and step > 0:
            self.open_selected()
        elif i == Page.CALIBRATION and step < 0 and self.batch:
            self.go(Page.PROJECT)
        elif i == Page.VIDEO and step < 0 and not self.batch and self.placement.value()["mode"] == "import":
            self.go(Page.LAYOUT)
        elif i == Page.VIDEO and step > 0:
            self.after_recordings()
        else:
            self.go(i + step)

    def commit_layout(self, destination, *, closing=False):
        """Leaving a new plan unchanged is an explicit choice only when going forward."""
        if not self.layout_dirty and not (self.new_layout and destination >= Page.CALIBRATION):
            return True
        w = self.need()
        data = self.placement.value()
        if not self.new_layout and data == self.initial_layout:
            self.layout_dirty = False
            return True
        if closing or destination < Page.LAYOUT:
            if confirm(self, "放弃本次布置", "机位调整尚未保存。放弃调整并离开？"):
                self.placement.set_layout(self.initial_layout)
                self.layout_dirty = False
                return True
            return False
        sheet = read_sheet(w.project_dir)
        changed = data["cameras"] != self.initial_layout["cameras"]
        moved = False
        if self.has_recordings or protected(w, sheet):
            action = choice(self, "已有拍摄资料", "调整后的布置用于哪次拍摄？原片和已有分析将保留。",
                            "新拍一次", "更正本次记录")
            if not action:
                return False
            if action == 1:
                self._add_member(False, destination, layout=data)
                return False
            if protected(w, sheet):
                name = group.safe_revision_name(w)
                draft = replace(sheet, plan=tuple(c["name"] for c in data["cameras"]))

                def correct(log):
                    new = save_sheet(w, draft, target_name=name, original=sheet)
                    group.save_layout(new, data)
                    return new

                self.run_task(correct, lambda new: self._select_new(new, Page.VIDEO))
                return False
        elif changed and w.status().has_calibration_toml:
            action = choice(self, "核对校准", "相机位置、朝向、镜头或成像设置是否发生了变化？",
                            "已变动或不确定", "仅更正记录")
            if not action:
                return False
            moved = action == 1
        group.save_layout(w, data, moved=moved)
        if moved:
            self.confirmed_calibration = None
        self.show_calibration_source(w.status())
        self.change_trial()
        return True

    def changed_setup(self):
        w = self.need()
        if self.has_recordings or protected(w, read_sheet(w.project_dir)):
            if not confirm(self, "机位变动", "新建一次试拍并重新布置机位。当前试次的录像和校准将保留。"):
                return
            self.confirmed_calibration = None
            self._add_member(False, Page.LAYOUT)
        else:
            self.confirmed_calibration = None
            group.save_layout(w, self.placement.value(), moved=True)
            self.show_calibration_source(w.status())
            self.go(Page.LAYOUT)

    def allow_trial_switch(self):
        if self.batch or self.setup.initial is None:
            return True
        try:
            if self.setup.read() == self.setup.initial:
                return True
        except ValueError:
            pass
        answer = choice(self, "切换试次", "当前试次的设置有修改，是否先保存？", "保存并切换", "放弃修改")
        return answer == 2 or (answer == 1 and self.save_settings())

    def calibration_key(self):
        return self.current_project, group.calibration_fingerprint(self.workspace.project_dir)

    def create_trial(self):
        w = self.need()
        if not self.allow_trial_switch():
            return
        status = w.status()
        reuse = status.has_calibration_toml and not status.calibration_pending and not group.info(w).calibration_changed
        key = self.calibration_key() if reuse else None
        if reuse and key != self.confirmed_calibration:
            action = choice(self, "本次连续拍摄", "机位、镜头、分辨率与拍摄方向是否和上次校准一致？",
                            "一致，沿用校准", "有变动或不确定")
            if not action:
                return
            if action == 2:
                return self._add_member(False, Page.LAYOUT)
        self._add_member(reuse, Page.VIDEO, key=key)

    def _select_new(self, member, destination):
        self.choose_name(member.name)
        self.go(destination)

    def _add_member(self, reuse, destination, layout=None, key=None):
        w = self.need()

        def done(member):
            self.confirmed_calibration = key
            self._select_new(member, destination)

        def create(log):
            return group.create_member(w, reuse, layout=layout, expected_calibration=key[1] if key else None)

        self.run_task(create, done)

    def save_recordings(self, original, draft, name):
        w = self.need()

        def done(target):
            if target.name != w.name:
                self.choose_name(target.name)
            else:
                self.refresh_picker()
                self.analysis_status.setText("\n".join(w.status().summary_lines()))
                self.change_trial()
            self.open_video()
            self.message(f"已保存「{group.info(target).title}」的录像。")

        self.run_task(lambda log: save_sheet(w, draft, target_name=name, original=original), done,
                      finally_=lambda: self.video.retry() if self.failure else None)

    def needs_calibration(self):
        status = self.need().status()
        return not self.batch and len(videos(self.trial)) > 1 and (
            not status.has_calibration_toml or status.calibration_pending or group.info(self.workspace).calibration_changed
        )

    def after_recordings(self):
        if self.needs_calibration():
            self.go(Page.CALIBRATION)
            self.message("进行三维分析前，请先完成本次机位的校准。")
        else:
            self.go(Page.PARAMETERS)

    def open_video(self):
        self.cameras.setCurrentIndex(0)
        self.devices_btn.setText("连接设备")
        self.go(Page.VIDEO)

    def toggle_devices(self):
        if self.cameras.currentIndex():
            self.open_video()
        else:
            self.cameras.setCurrentIndex(1)
            self.devices_btn.setText("返回录像")

    def sync_options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("同步与时间偏移")
        layout = QVBoxLayout(dialog)
        offsets = self.offsets.text()
        checked = self.cam_sync.isChecked()
        layout.addWidget(note("公共时刻加偏移得到对应机位时刻。接收时间不能证明同时曝光。"))
        layout.addWidget(form(("各机位偏移 · 秒", self.offsets)))
        layout.addWidget(self.cam_sync)
        layout.addWidget(box(None, btn("取消", dialog.reject), btn("确定", dialog.accept, primary=True)))
        dialog.resize(510, 185)
        ok = dialog.exec()
        self.offsets.setParent(None)
        self.cam_sync.setParent(None)
        if not ok:
            self.offsets.setText(offsets)
            self.cam_sync.setChecked(checked)
        dialog.deleteLater()
        return ok

    def preview_video(self):
        if self.sync_options():
            self.preview("video")

"""Desktop navigation and the boundary between a project and an individual take."""
from __future__ import annotations

from enum import IntEnum
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout

from . import paths, trial_group as group, project_folders
from .lab_projects import trial_dirs, videos
from .lab_project_page import ProjectPage, child, parent_of
from .lab_ui import box, btn, choice, confirm, form, note, text_input
from .trial_recordings import RECORD, inspect_sheet, protected, read_sheet, save_sheet
from .workspace import ProjectWorkspace


def display_views(trial, count):
    from .trial_recordings import view_names, view_name

    try:
        plan = view_names(trial) if trial else ()
    except (ValueError, OSError):
        plan = ()
    return [view_name(plan, n + 1) for n in range(count)]


class Page(IntEnum):
    ENVIRONMENT, PROJECT, LAYOUT, VIDEO, CALIBRATION, ANALYSIS, RESULTS = range(7)


def related_trials(trial, sheet, keys):
    """Prefer verified IDs for old retakes; never navigate to a guessed sibling."""
    if not sheet.trial_id and not sheet.recordings:
        return []
    parent = trial.parent.relative_to(paths.PROJECTS_DIR)
    rows = {}
    for key in keys:
        folder = paths.PROJECTS_DIR / key
        if folder == trial or not (folder / RECORD).is_file():
            continue
        try:
            rows[key] = read_sheet(folder)
        except (ValueError, OSError):
            continue
    current = trial.relative_to(paths.PROJECTS_DIR).as_posix()
    links = {}

    def original_key(reference):
        if not reference or Path(reference).name != reference:
            return ""
        key = (parent / reference).as_posix()
        return key if key in keys else ""

    if sheet.retake_of:
        source = original_key(sheet.retake_of)
        if sheet.retake_id and getattr(rows.get(source), "trial_id", None) != sheet.retake_id:
            matches = [k for k, r in rows.items() if r.trial_id == sheet.retake_id and not r.revision_of]
            source = matches[0] if len(matches) == 1 else ""
        if source:
            links[source] = "原项目"
    prior = original_key(sheet.revision_of)
    if prior and getattr(rows.get(prior), "trial_id", None) == sheet.trial_id:
        links[prior] = "修正前"
    for name, other in rows.items():
        sibling = Path(name).parent == parent
        if (other.retake_id and other.retake_id == sheet.trial_id and not sheet.revision_of
                or not other.retake_id and sibling and other.retake_of == trial.name):
            links[name] = f"补拍　{other.reason}"
        elif other.revision_of and sibling and other.revision_of == trial.name and other.trial_id == sheet.trial_id:
            links[name] = "修正版"
    return [(paths.PROJECTS_DIR / name, f"{relation}　{name}") for name, relation in links.items() if name != current]


class TrialFlow(ProjectPage):
    def load_members(self):
        w = self.workspace
        members = trial_dirs(w.project_dir) if self.batch else [w.project_dir]
        self.entries = [(path, path.name) for path in members]
        with QSignalBlocker(self.trials):
            self.trials.clear()
            for path, title in self.entries:
                self.trials.addItem(title, str(path))
            self.trials.setCurrentIndex(max(0, self.trials.findData(str(w.project_dir))))
        self.cameras.setCurrentIndex(0)
        self.video_buttons[1].setChecked(True)
        self.devices_btn.setEnabled(not self.batch)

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
                keys = project_folders.projects()
                history = related_trials(path, sheet, keys)
                members = group._index(paths.PROJECTS_DIR, keys=keys)
                for folder, other in members.items():
                    key = folder.relative_to(paths.PROJECTS_DIR).as_posix()
                    if key == w.name or any(p == folder for p, _ in history):
                        continue
                    relation = ""
                    if other.parent_id and other.parent_id == member.trial_id:
                        relation = "后续项目"
                    elif member.parent_id and member.parent_id == other.trial_id:
                        relation = "来源项目"
                    elif member.group_id and other.group_id == member.group_id:
                        relation = other.title
                    if relation:
                        history.append((folder, f"{relation}　{key}"))
                archive = paths.WORKSPACE_ROOT / ".lab/history" / w.name
                if archive.is_dir():
                    history.append((archive, "查看历史文件"))
        except (ValueError, OSError) as exc:
            self.message(exc)
        self.video.set_trial(path, self.entries, member.note, batch=self.batch, protected=not safe, history=history)
        calibrate = self.needs_calibration()
        self.video.next.setText("前往校准" if calibrate else "进入分析")
        self.to_video.setText("进入分析" if self.has_recordings and self.recordings_ready else "添加录像")
        order = "　→　".join(plan)
        self.device_order.setToolTip(order)
        self.device_order.setText(self.device_order.fontMetrics().elidedText(order, Qt.ElideRight, 700))
        self.device_order.setVisible(bool(plan))
        self.can_move = not self.has_recordings and w.status().has_calibration_toml and safe
        layout = member.layout
        if not plan and not layout and (self.has_recordings or self.has_results or self.report_available or self.can_move or len(self.entries) > 1):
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
        elif path == paths.WORKSPACE_ROOT / ".lab/history" / self.need().name:
            self.open_path(path)
        elif not self.batch and path.is_relative_to(paths.PROJECTS_DIR):
            key = path.relative_to(paths.PROJECTS_DIR).as_posix()
            if key in project_folders.projects():
                self.open_project(key)

    def update_note(self, text):
        group.save_note(self.need(), text)
        self.video.set_note(text)
        self.message("备注已保存。")

    def layout_edited(self):
        self.layout_dirty = True

    def continue_layout(self):
        if self.new_layout:
            self.layout_dirty = True
        self.go(Page.VIDEO)

    def advance(self, step):
        i = self.pages.currentIndex()
        if i == Page.PROJECT and step > 0:
            self.open_selected()
        elif i == Page.VIDEO and step < 0 and self.batch:
            self.go(Page.PROJECT)
        elif i == Page.VIDEO and step > 0:
            self.after_recordings()
        elif i == Page.CALIBRATION and step > 0:
            self.after_calibration()
        else:
            self.go(i + step)

    def commit_layout(self, destination, *, closing=False):
        if not self.layout_dirty:
            return True
        w = self.need()
        data = self.placement.value()
        if not self.new_layout and data == self.initial_layout:
            self.layout_dirty = False
            return True
        moved = False
        if self.can_move and data["cameras"] != self.initial_layout["cameras"]:
            action = choice(self, "核对校准", "相机位置、朝向、镜头或成像设置是否发生了变化？",
                            "已变动或不确定", "仅更正记录")
            if not action:
                return False
            moved = action == 1
        try:
            group.save_layout(w, data, moved=moved)
        except (ValueError, OSError) as exc:
            if confirm(self, "未保存机位", str(exc) + "　放弃修改将恢复上次保存的布置。", "放弃修改"):
                self.placement.set_layout(self.initial_layout)
                self.layout_dirty = False
                return True
            return False
        self.show_calibration_source(w.status())
        self.change_trial()
        return True

    def changed_setup(self):
        w = self.need()
        if not confirm(self, "机位变动", "移动后需要重新校准，旧参数会保留。", "重新布置"):
            return
        group.save_layout(w, self.placement.value(), moved=True)
        self.show_calibration_source(w.status())
        self.go(Page.LAYOUT)

    def allow_trial_switch(self):
        if not self.workspace or self.batch or self.setup.initial is None:
            return True
        try:
            if self.setup.read() == self.setup.initial:
                return True
        except ValueError:
            pass
        answer = choice(self, "切换项目", "当前项目的设置有修改，是否先保存？", "保存并切换", "放弃修改")
        return answer == 2 or (answer == 1 and self.save_settings())

    def calibration_key(self):
        return self.current_project, group.calibration_fingerprint(self.workspace.project_dir)

    def derive_project(self, source):
        if not self.allow_trial_switch():
            return
        w = ProjectWorkspace(source)
        if w.status().is_batch:
            raise ValueError("请选择独立项目。批处理目录请先按原结构导入。")
        name, ok = text_input(self, "基于此项目新建", "项目名称", text=Path(group.derived_name(w)).name)
        if not ok:
            return
        key = child(parent_of(source), name)
        status = w.status()
        fingerprint = group.calibration_fingerprint(w.project_dir)
        reuse = False
        if (fingerprint and not status.calibration_pending and not group.info(w).calibration_changed
                and self.confirmed_calibration == (w.name, fingerprint)):
            reuse = True
        elif fingerprint and not status.calibration_pending and not group.info(w).calibration_changed:
            answer = choice(self, "沿用原校准", "机位、镜头、分辨率与拍摄方向是否和原项目一致？",
                            "一致，沿用校准", "有变动或不确定")
            if not answer:
                return
            reuse = answer == 1

        def done(member):
            self.choose_name(member.name)
            self.confirmed_calibration = (member.name, fingerprint) if reuse else None
            self.go(Page.VIDEO if reuse else Page.LAYOUT)

        self.run_task(lambda log: group.derive(w, key, reuse=reuse, expected_calibration=fingerprint), done)

    def save_recordings(self, original, draft, name):
        w = self.need()

        def done(target):
            if target.name != w.name:
                self.choose_name(target.name)
            else:
                self.refresh_picker()
                self.analysis_status.setText(w.status().summary_lines()[0])
                self.analysis_status.setToolTip("\n".join(w.status().summary_lines()))
                self.change_trial()
            self.open_video()
            self.message(f"已保存「{target.name}」的录像。")

        approved = self.video.archive_approval is draft
        self.run_task(lambda log: save_sheet(w, draft, original=original, preserve_history=True,
                                              allow_archive=approved), done,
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
            self.go(Page.ANALYSIS)

    def after_calibration(self):
        if self.has_recordings and self.recordings_ready:
            self.go(Page.ANALYSIS)
        else:
            self.open_video()

    def open_video(self):
        self.video_mode(0)
        self.go(Page.VIDEO)

    def video_mode(self, index):
        if index and (self.batch or not self.video.allow_leave()):
            self.video_buttons[1].setChecked(True)
            return
        self.cameras.setCurrentIndex(index)
        self.video_buttons[int(index == 0)].setChecked(True)
        self.mobile.tick()

    def sync_options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("同步与时间偏移")
        layout = QVBoxLayout(dialog)
        offsets = self.offsets.text()
        checked = self.cam_sync.isChecked()
        layout.addWidget(note("公共时刻加偏移得到对应机位时刻。接收时间不能证明同时曝光。"))
        layout.addWidget(form(("各机位偏移 · 秒", self.offsets)))
        layout.addWidget(self.cam_sync)
        self.offsets.show()
        self.cam_sync.show()
        layout.addWidget(box(None, btn("取消", dialog.reject), btn("确定", dialog.accept, primary=True)))
        dialog.resize(510, 185)
        ok = dialog.exec()
        self.offsets.setParent(self)
        self.cam_sync.setParent(self)
        if not ok:
            self.offsets.setText(offsets)
            self.cam_sync.setChecked(checked)
        dialog.deleteLater()
        return ok

    def preview_video(self):
        if self.sync_options():
            self.preview("video")

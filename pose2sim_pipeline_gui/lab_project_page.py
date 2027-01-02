"""Project picker. Categories are real folders, never an analysis workspace."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PureWindowsPath

from PySide6.QtCore import QFileSystemWatcher, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QListWidget, QListWidgetItem, QMenu,
    QStyle, QStyledItemDelegate,
)

from . import project_folders as folders, project_locations, paths, trial_group as group
from .lab_projects import copy_project, demo_project, fresh
from .lab_ui import box, btn, choice, col, confirm, icon, label, line, prompt, text_input
from .workspace import ProjectWorkspace


def child(parent, leaf):
    return (Path(parent) / paths.project_leaf(leaf)).as_posix()


def parent_of(key):
    return Path(key).parent.as_posix() if "/" in key else ""


class _ProjectRow(QStyledItemDelegate):
    """Draw one continuous highlight, including the icon, even at Windows high DPI."""
    def paint(self, painter: QPainter, option, index):
        painter.save()
        selected = option.state & QStyle.State_Selected
        if selected or option.state & QStyle.State_MouseOver:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#eeeee9" if selected else "#f7f7f5"))
            painter.drawRoundedRect(option.rect.adjusted(0, 2, -1, -2), 7, 7)
        rect = option.rect.adjusted(13, 0, -13, 0)
        index.data(Qt.DecorationRole).paint(painter, rect.left(), rect.center().y() - 10, 20, 20)
        painter.setFont(option.font)
        painter.setPen("#22221e")
        rect.adjust(32, 0, 0, 0)
        text = QFontMetrics(option.font).elidedText(index.data(), Qt.ElideMiddle, rect.width())
        painter.drawText(rect, Qt.AlignVCenter | Qt.AlignLeft, text)
        painter.restore()


class ProjectList(QListWidget):
    relocate = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("项目文件")
        self.setItemDelegate(_ProjectRow(self))
        self.setStyleSheet("QListWidget{border:0;background:white;padding:0;outline:0} QListWidget::item{height:48px}")
        self.setMouseTracking(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setDropIndicatorShown(False)

    def dragMoveEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        if (event.source() is self and target and target != self.currentItem()
                and target.data(Qt.UserRole + 1)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        source = self.currentItem()
        event.ignore()  # The model changes only after the filesystem transaction succeeds.
        if (event.source() is self and source and target and target != source
                and target.data(Qt.UserRole + 1)):
            self.relocate.emit(source.data(Qt.UserRole), target.data(Qt.UserRole))


class ProjectPage:
    def watch_projects(self):
        self.project_watcher = QFileSystemWatcher(self)
        self.project_timer = QTimer(self, singleShot=True, interval=350)
        self.project_timer.timeout.connect(self.sync_projects)
        self.project_watcher.directoryChanged.connect(self.schedule_sync)
        self.location_issues = {}
        self.syncing_projects = False
        return self.sync_projects(startup=True)

    def schedule_sync(self, *_):
        # Only direct children of categories are monitored. Never watch frame trees.
        self.project_timer.start()

    def sync_projects(self, *, startup=False):
        if self.syncing_projects:
            return ""
        if self.busy or (self.list.isVisible() and self.list.state() == QAbstractItemView.DraggingState):
            self.schedule_sync()
            return ""
        self.project_timer.stop()
        self.syncing_projects = True
        try:
            changes = project_locations.synchronize()
            self.location_issues = changes.blocked
            existing = set(self.project_watcher.directories())
            wanted = {str(path) for path in changes.watched}
            if existing - wanted:
                self.project_watcher.removePaths(sorted(existing - wanted))
            if wanted - existing:
                self.project_watcher.addPaths(sorted(wanted - existing))
            self.folder = changes.moved.get(self.folder, self.folder)
            while self.folder and paths.PROJECTS_DIR / self.folder not in changes.watched:
                self.folder = parent_of(self.folder)
            name = self.prefs.value("recent", "") if startup else self.current_project
            new = changes.moved.get(name, name)
            if name and new != name and not startup:
                self._follow_project(new)
                self.message(f"项目已移动到「{new}」。")
            elif name and (new in changes.blocked or new in changes.missing or
                           not (paths.PROJECTS_DIR / new).is_dir()):
                if not startup:
                    self._detach_project()
                self.message(changes.blocked.get(new, f"未找到「{name}」，原有结果和历史仍保留。"))
                new = ""
            selection = self.list.currentItem()
            selected = selection.data(Qt.UserRole) if selection else None
            scroll = self.list.verticalScrollBar().value()
            self.refresh_picker()
            if selected:
                selected = changes.moved.get(selected, selected)
                for index in range(self.list.count()):
                    if self.list.item(index).data(Qt.UserRole) == selected:
                        self.list.setCurrentRow(index)
                        self.list.verticalScrollBar().setValue(scroll)
                        break
            self.update_controls()
            if changes.issues:
                self.message("\n".join(changes.issues))
            return new
        except (ValueError, OSError) as exc:
            if self.workspace and not self.workspace.project_dir.is_dir():
                self._detach_project()
            if startup:
                self.refresh_picker()
            self.message(f"无法同步项目位置。{exc}")
            return ""
        finally:
            self.syncing_projects = False

    def _detach_project(self):
        from .lab_trial_view import Page

        self.workspace = self.trial = None
        self.current_project = ""
        self.layout_dirty = False
        self.trials.clear()
        self.setup.initial = None
        self.video.set_trial(None, [])
        self.go(Page.PROJECT)
        self.update_controls()

    def _follow_project(self, name):
        """Rebind file-backed views while retaining edits to this measurement."""
        old = self.workspace.project_dir
        new = paths.PROJECTS_DIR / name
        layout = self.placement.value() if self.layout_dirty else None
        draft = self.video.editor.result_sheet if self.video.editor else None
        index = self.trials.currentIndex()
        self.choose_name(name, keep_fields=True)
        if self.batch and 0 <= index < self.trials.count():
            self.trials.setCurrentIndex(index)
        if layout is not None:
            self.placement.set_layout(layout)
            self.layout_dirty = True
        if draft:
            rows = tuple(replace(r, path=new / r.path.relative_to(old))
                         if r.path.is_relative_to(old) else r for r in draft.recordings)
            self.video.edit(draft=replace(draft, recordings=rows))

    def project_page(self):
        self.folder = ""
        self.list = ProjectList()
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.project_menu)
        self.list.relocate.connect(self.move_item)
        self.list.itemClicked.connect(self.select_project)
        self.list.itemActivated.connect(lambda item: self.open_selected())
        self.open_project_btn = btn("打开项目", self.open_selected, "open")
        self.list.currentItemChanged.connect(self.pick_changed)
        self.empty = label("还没有项目。新建一个项目，或导入已有项目。", "status")
        self.folder_title = btn("我的项目", self.folder_menu, kind="flat")
        self.back_folder = btn("", lambda: self.browse(parent_of(self.folder)), "prev", kind="flat")
        self.back_folder.setToolTip("返回上级文件夹")
        self.back_folder.setAccessibleName("返回上级文件夹")
        return col(
            box(self.back_folder, self.folder_title, None,
                btn("载入示例", self.demo, kind="flat"), btn("新建文件夹", self.create_folder, "folder", kind="flat"),
                btn("导入项目", self.import_project, "open"), btn("新建项目", self.create, "add", True), gap=8),
            line(), self.empty, (self.list, 1), box(None, self.open_project_btn), gap=14,
        )

    def folder_menu(self):
        if not self.folder:
            return
        menu = QMenu(self.list)
        menu.addAction("我的项目").setData("")
        key = ""
        for part in Path(self.folder).parts:
            key = child(key, part)
            menu.addAction(key.replace("&", "&&")).setData(key)
        action = menu.exec(self.folder_title.mapToGlobal(self.folder_title.rect().bottomLeft()))
        if action:
            self.browse(action.data())
        menu.deleteLater()

    def browse(self, parent):
        self.folder = parent
        self.refresh_picker()
        self.update_controls()

    def pick_changed(self, item):
        self.open_project_btn.setEnabled(item is not None)
        self.open_project_btn.setText("打开文件夹" if item and item.data(Qt.UserRole + 1) else "打开项目")

    def refresh_picker(self):
        directories, projects = folders.contents(self.folder)
        self.list.clear()
        self.empty.setVisible(not (directories or projects))
        self.open_project_btn.setEnabled(False)
        self.current_project = self.workspace.name if self.workspace else ""
        self.back_folder.setVisible(bool(self.folder))
        heading = "我的项目" + (" / " + self.folder.replace("/", " / ") if self.folder else "")
        self.folder_title.setText(self.folder_title.fontMetrics().elidedText(heading, Qt.ElideLeft, 197).replace("&", "&&"))
        self.folder_title.setToolTip(heading)
        self.folder_title.setEnabled(True)
        projects = sorted(projects, key=lambda key: (paths.PROJECTS_DIR / key).stat().st_mtime_ns, reverse=True)
        for is_dir, items in ((True, sorted(directories, key=str.casefold)), (False, projects)):
            for key in items:
                item = QListWidgetItem(icon("folder" if is_dir else "book"), Path(key).name, self.list)
                item.setData(Qt.UserRole, key)
                item.setData(Qt.UserRole + 1, is_dir)
                if key in getattr(self, "location_issues", {}):
                    item.setToolTip(self.location_issues[key])
                    item.setIcon(icon("folder" if is_dir else "book", "#955024"))
                else:
                    item.setToolTip(str(paths.PROJECTS_DIR / key))
                if key == self.current_project:
                    self.list.setCurrentItem(item)

    def select_project(self, item):
        issue = self.location_issues.get(item.data(Qt.UserRole))
        if issue:
            self.message(issue)
            return
        if not item.data(Qt.UserRole + 1):
            name = item.data(Qt.UserRole)
            if name != self.current_project:
                if self.allow_trial_switch():
                    self.choose_name(name)
                else:
                    self.refresh_picker()

    def open_selected(self):
        item = self.list.currentItem()
        if not item:
            return
        key = item.data(Qt.UserRole)
        if key in self.location_issues:
            self.message(self.location_issues[key])
            return
        if item.data(Qt.UserRole + 1):
            self.browse(key)
        else:
            self.open_project(key)

    def open_project(self, key):
        from .lab_trial_view import Page

        if key != self.current_project:
            if not self.allow_trial_switch():
                return
            self.choose_name(key)
        if self.has_recordings or self.batch:
            self.open_video()
        elif self.has_results or self.report_available:
            self.go(Page.RESULTS)
        elif group.info(self.workspace).layout or self.device_order.text():
            self.open_video()
        else:
            self.go(Page.LAYOUT)

    def create_folder(self):
        name, ok = text_input(self, "新建文件夹", "文件夹名称")
        if ok:
            folders.create_folder(child(self.folder, name))
            self.sync_projects()

    def create(self):
        if not self.allow_trial_switch():
            return
        name, ok = text_input(self, "新建项目", "项目名称")
        if ok:
            w = fresh(child(self.folder, name))
            w.create()
            self.sync_projects()
            self.choose_name(w.name)
            self.open_project(w.name)

    def import_project(self):
        source = QFileDialog.getExistingDirectory(self, "选择已有项目")
        if not source:
            return
        path = Path(source).resolve()
        if path.is_relative_to(paths.PROJECTS_DIR):
            key = path.relative_to(paths.PROJECTS_DIR).as_posix()
            if folders.is_folder(key):
                self.browse(key)
                return
            if folders.hidden(key):
                folders.restore(key)
            if key not in folders.contents(parent_of(key))[1]:
                raise ValueError("请选择项目目录，不要选择项目内的子目录。")
            self.open_project(key)
        else:
            self.copy_from(path, path.name, external=True)

    def copy_from(self, path, suggested, *, external=False):
        if not self.allow_trial_switch():
            return
        name, ok = text_input(self, "导入项目" if external else "另存项目副本", "项目名称", text=suggested)
        if ok:
            target = child(self.folder, name)
            self.run_task(lambda log: copy_project(target, path, single=not external),
                          lambda w: self.open_project(w.name))

    def demo(self):
        key = "MotionLab_Demo"
        if (paths.PROJECTS_DIR / key).exists():
            if folders.hidden(key):
                folders.restore(key)
            self.open_project(key)
        else:
            self.run_task(lambda log: demo_project(), lambda w: self.open_project(w.name))

    def project_menu(self, pos):
        item = self.list.itemAt(pos)
        if not item:
            return
        key, directory = item.data(Qt.UserRole), item.data(Qt.UserRole + 1)
        if key in self.location_issues:
            self.message(self.location_issues[key])
            return
        name = Path(key).name
        menu = QMenu(self.list)
        actions = {}
        if not directory:
            actions["基于此项目新建"] = lambda: self.derive_project(key)
            actions["另存项目副本…"] = lambda: self.copy_from(paths.PROJECTS_DIR / key, name[:72] + "_副本")
        actions.update({"重命名…": lambda: self.rename_item(key), "移动到…": lambda: self.pick_destination(key),
                        "删除文件夹…" if directory else "删除项目…": lambda: self.remove_item(key, directory)})
        for text in actions:
            menu.addAction(text)
        action = menu.exec(self.list.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if action:
            actions[action.text()]()

    def _capture_in_use(self, key):
        monitor = getattr(self, "monitor", None)
        if monitor and monitor.session.holds_project(key):
            self.message("此项目正在准备、录制或核收数据。请取消准备，或等全部文件保存并核收后再整理。")
            return True
        ctl = self.mobile.control
        if ctl and ctl.active:
            active = PureWindowsPath(ctl.active["project"])
            if active.is_relative_to(PureWindowsPath(key)) or ctl.current(ProjectWorkspace(key)):
                self.message("手机正在使用此项目，请先取消准备或核实全部手机已停录。")
                return True
        return False

    def rename_item(self, key):
        if self._capture_in_use(key):
            return
        name, ok = text_input(self, "重命名", "新名称", text=Path(key).name)
        if ok:
            target = child(parent_of(key), name)
            if target != key:
                self.relocate_item(key, target)

    def pick_destination(self, key):
        if self._capture_in_use(key):
            return
        dialog, layout = prompt(self, "移动到", 460)
        dest = QListWidget()
        for path in ["", *folders.folders()]:
            if path != parent_of(key) and path != key and not path.startswith(key + "/"):
                QListWidgetItem(path or "我的项目", dest).setData(Qt.UserRole, path)
        layout.addWidget(dest)
        move = btn("移动", dialog.accept, primary=True)
        move.setEnabled(False)
        dest.currentRowChanged.connect(lambda i: move.setEnabled(i >= 0))
        layout.addWidget(box(None, btn("取消", dialog.reject), move))
        if dialog.exec() == QDialog.Accepted and dest.currentItem():
            self.move_item(key, dest.currentItem().data(Qt.UserRole))
        dialog.deleteLater()

    def move_item(self, key, to):
        self.relocate_item(key, child(to, Path(key).name))

    def relocate_item(self, key, target):
        if self._capture_in_use(key):
            return
        current = self.current_project
        active = current == key or current.startswith(key + "/")
        if active and not self.allow_trial_switch():
            return
        def done(_):
            if active:
                self.choose_name(target + current[len(key):])
            else:
                self.refresh_picker()
        self.run_task(lambda log: folders.move(key, target), done)

    def remove_item(self, key, directory):
        if self._capture_in_use(key):
            return
        if directory:
            if not confirm(self, "删除文件夹", f"删除「{key}」并将里面的项目和文件夹移到上一级。", "删除文件夹"):
                return
            current = self.current_project
            active = current.startswith(key + "/")
            if active and not self.allow_trial_switch():
                return
            def done(_):
                if active:
                    self.choose_name((Path(parent_of(key)) / Path(current).relative_to(key)).as_posix())
                else:
                    self.refresh_picker()
            self.run_task(lambda log: folders.dissolve(key), done)
            return
        action = choice(self, "删除项目", f"「{key}」\n从列表移除会保留全部文件，可通过导入项目重新打开。"
                        "永久删除会清除本地项目、录像、结果和历史，外部原片不受影响。", "从列表移除", "永久删除…")
        if not action or (action == 2 and not confirm(self, "永久删除项目",
                f"将永久删除「{key}」的项目文件、录像、结果和历史。此操作无法撤销。", "永久删除")):
            return
        if key == self.current_project and not self.allow_trial_switch():
            return
        def removed(_):
            if key == self.current_project:
                self.workspace = self.trial = None
                self.prefs.remove("recent")
                self.trials.clear()
                self.setup.initial = None
                self.message("项目已从列表移除。" if action == 1 else "项目已删除。")
            self.refresh_picker()
            self.update_controls()
        self.run_task(lambda log: (folders.hide if action == 1 else folders.remove)(key), removed)

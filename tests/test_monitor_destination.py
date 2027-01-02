"""Destination ownership when the single monitor returns from a separate window."""

import pytest
import test_trial_desktop
from PySide6.QtWidgets import QApplication, QComboBox, QDialog

from pose2sim_pipeline_gui.desktop import Page
from pose2sim_pipeline_gui.workspace import ProjectWorkspace
from test_realtime_capture import Lens
from test_realtime_session import spin
from test_realtime_surface import enter_project

dashboard = test_trial_desktop.dashboard


class _SecondLens(Lens):
    """The input integrity check must see two genuinely different streams."""

    def __init__(self, *args):
        super().__init__(*args)
        self.i = 90


def _open_views(window):
    monitor = enter_project(window)
    session = monitor.session
    assert session.project.name == window.workspace.name
    for number in range(len(window.mobile.plan)):
        session.attach(str(number), f"测试机位 {number + 1}", opener=_SecondLens if number else Lens)
    spin(lambda: all(view.frame is not None for view in session.views.values()))
    return monitor


def _switch_and_dock(window, monitor, destination):
    monitor.pop_out.click()
    assert monitor.isWindow()
    window.go(Page.PROJECT)
    window.choose_name(destination.name)
    window.video_mode(2)
    window.go(Page.VIDEO)
    QApplication.processEvents()
    assert window.mobile.detached.isVisible()
    monitor.close()
    QApplication.processEvents()
    assert window.current_project == destination.name
    assert monitor.isVisible() and monitor.embedded and not monitor.quick


@pytest.mark.parametrize("occupied", [False, True])
def test_idle_dock_never_prepares_previous_project(dashboard, occupied):
    w = dashboard
    monitor = _open_views(w)
    s = monitor.session
    first = w.workspace
    second = ProjectWorkspace("项目B")
    second.create()
    if occupied:
        saved = second.project_dir / "source/realtime/previous/session.json"
        saved.parent.mkdir(parents=True)
        saved.write_text("{}", encoding="utf-8")
    _switch_and_dock(w, monitor, second)
    try:
        monitor.save_video.setChecked(True)
        monitor.action()
        assert s.armed and s.output.name != first.name
        if occupied:
            assert s.output.name not in (first.name, second.name)
            assert saved.read_text(encoding="utf-8") == "{}"
        else:
            assert s.output.name == second.name
    finally:
        if s.armed:
            s.stop()


def test_redocking_in_same_project_keeps_user_selected_destination(dashboard):
    w = dashboard
    monitor = _open_views(w)
    destination = ProjectWorkspace("指定试次")
    destination.create()
    monitor.destination()
    dialog = next(d for d in monitor.findChildren(QDialog) if d.accessibleName() == "保存到项目")
    target = dialog.findChild(QComboBox)
    index = target.findData(destination.name)
    assert index >= 0
    target.setCurrentIndex(index)
    dialog.accept()
    assert monitor.session.project.name == destination.name
    monitor.pop_out.click()
    monitor.close()
    QApplication.processEvents()
    assert monitor.embedded and monitor.session.project.name == destination.name


def test_recording_survives_docking_in_other_project(dashboard, monkeypatch):
    w = dashboard
    monitor = _open_views(w)
    s = monitor.session
    first = w.workspace
    second = ProjectWorkspace("项目B")
    second.create()
    cameras = [v.camera for v in s.views.values()]
    monitor.save_video.setChecked(True)
    monitor.action()
    try:
        monitor.action()
        spin(lambda: all(camera.written > 3 for camera in cameras))
        take = s.take
        _switch_and_dock(w, monitor, second)
        assert s.recording and s.take == take and s.output.name == first.name
        assert [v.camera for v in s.views.values()] == cameras
        with monkeypatch.context() as patch:
            patch.setattr(w, "run_task", lambda *a, **kw: pytest.fail("cannot move an active output"))
            w.relocate_item(first.name, "不应移动")
        before = [c.written for c in cameras]
        spin(lambda: all(c.written > frames for c, frames in zip(cameras, before)))
    finally:
        if s.busy:
            monitor.action()
        spin(lambda: not s.jobs)
    assert not s.error
    assert (first.project_dir / "source/captures" / take / "session.json").is_file()
    assert all(slot["state"] == "published" for slot in s.store.status(take)["devices"].values())
    assert not (second.project_dir / "source/captures" / take).exists()


def test_project_edits_are_scoped_to_the_capture_and_its_parents(dashboard, monkeypatch):
    from pose2sim_pipeline_gui import lab_project_page as page, project_folders

    w = dashboard
    monitor = _open_views(w)
    s = monitor.session
    project_folders.create_folder("组")
    output = ProjectWorkspace("组/试次")
    output.create()
    s.prepare(True, False, output)
    called = []
    monkeypatch.setattr(w, "run_task", lambda *a, **kw: called.append("scheduled"))
    monkeypatch.setattr(page, "text_input", lambda *a, **kw: pytest.fail("must stop before renaming"))
    monkeypatch.setattr(page, "choice", lambda *a, **kw: pytest.fail("must stop before removing"))
    monkeypatch.setattr(page, "confirm", lambda *a, **kw: pytest.fail("must stop before dissolving"))
    monkeypatch.setattr(page, "prompt", lambda *a, **kw: pytest.fail("must stop before moving"))
    try:
        for key in ("组", output.name):
            w.rename_item(key)
            w.pick_destination(key)
            w.relocate_item(key, "改名")
            w.remove_item(key, key == "组")
        w.move_item(output.name, "")
        assert not called and s.armed
        for other in ("组/试次二", "组二", "另一组/试次"):
            w.relocate_item(other, "新的名字")
        assert len(called) == 3
    finally:
        s.stop()
    assert not s.holds_project(output.name)
    w.relocate_item(output.name, "改名")
    assert len(called) == 4


@pytest.mark.parametrize("change", ["directory", "trial", "order"])
def test_same_path_is_not_proof_of_prepared_trial(dashboard, change):
    import json
    import shutil
    from uuid import uuid4

    from pose2sim_pipeline_gui.trial_recordings import RECORD

    monitor = _open_views(dashboard)
    s = monitor.session
    s.prepare(True, False, dashboard.workspace)
    folder = s.output.project_dir
    try:
        if change == "directory":
            # Reproduce replacement by a copy with the exact same trial metadata.
            other = folder.with_name("原目录")
            folder.rename(other)
            shutil.copytree(other, folder)
        else:
            file = folder / RECORD
            sheet = json.loads(file.read_bytes())
            if change == "order":
                sheet["plan"].reverse()
            else:
                sheet["trial_id"] = uuid4().hex
            file.write_text(json.dumps(sheet), encoding="utf-8")
        with pytest.raises(ValueError, match="取消准备"):
            s.begin()
        assert not s.recording
        assert not (folder / "source/captures").exists()
        assert not (folder / "source/realtime").exists()
        assert not (folder / "source/recording_calibration").exists()
        assert all(not view.camera.written for view in s.views.values())
    finally:
        s.stop()


def test_guard_follows_async_finalization_and_receipt_not_next_selection(dashboard, monkeypatch):
    from threading import Event

    from pose2sim_pipeline_gui import realtime_session

    monitor = _open_views(dashboard)
    s = monitor.session
    first = dashboard.workspace
    gate = Event()
    original = realtime_session.finish_clip

    def pause(*args):
        assert gate.wait(10)
        return original(*args)

    monkeypatch.setattr(realtime_session, "finish_clip", pause)
    s.prepare(True, False, first)
    try:
        s.begin()
        spin(lambda: all(v.camera.written > 4 for v in s.views.values()))
        assert s.holds_project(first.name)
        s.stop()
        assert not s.busy and s.holds_project(first.name)
        take = s.take
        # Opening another idle destination must not discard the previous guard.
        s.take = ""
        s.saved = s.output = None
        assert s.holds_project(first.name)
        assert not s.holds_project(first.name + "新")
    finally:
        if s.busy:
            s.stop()
        gate.set()
        spin(lambda: not s.jobs)
    actual = s.store.status(take)
    assert all(slot["state"] == "published" for slot in actual["devices"].values())
    with monkeypatch.context() as patch:
        patch.setattr(s.store, "status", lambda uid: {"devices": {"one": {"state": "verified"}}})
        assert s.holds_project(first.name)
    assert not s.holds_project(first.name)
    assert not s.error


def test_data_only_guard_lasts_until_writer_has_closed(dashboard, monkeypatch):
    from threading import Event

    monitor = _open_views(dashboard)
    s = monitor.session
    gate = Event()
    project = dashboard.workspace
    # No model is required to test the journal's ownership.
    monitor.timer.stop()
    s.prepare(False, True, project)
    try:
        s.begin()
        finish = s.measure.finish

        def pause():
            assert gate.wait(10)
            return finish()

        monkeypatch.setattr(s.measure, "finish", pause)
        s.stop()
        assert not s.busy and s.jobs
        assert s.holds_project(project.name)
        assert not s.holds_project(project.name + "2")
    finally:
        gate.set()
        if s.busy:
            s.stop()
        spin(lambda: all(job.done() for _, job in s.jobs))
        s.poll()
    assert not s.holds_project(project.name)
    assert (project.project_dir / "source/realtime" / s.take / "session.json").is_file()

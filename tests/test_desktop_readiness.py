"""Exercise checklist and device UI without opening cameras or downloading any models."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QPushButton, QWidget

from pose2sim_pipeline_gui import lab_devices as devices
from pose2sim_pipeline_gui import lab_readiness as readiness
from pose2sim_pipeline_gui.kineo_ui import KineoPanel, runtime
from pose2sim_pipeline_gui.models import EnvironmentStatus


@pytest.fixture
def status():
    return EnvironmentStatus(
        python_path=Path("python.exe"),
        python_version="3.11.15",
        pose2sim_version="0.10.51",
        opensim_version="4.5.2",
        customtkinter_version=None,
        plotly_version="6",
        openpyxl_version="3",
        pandas_version="2",
        pillow_version="12",
        toml_version="0.10",
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
        gpu_hint="CPU",
        errors=["缺少 customtkinter。"],
        caliscope_gui_available=False,
    )


@pytest.fixture
def ui():
    app = QApplication.instance() or QApplication([])
    widgets = []

    def register(widget):
        widget.setAttribute(Qt.WA_DontShowOnScreen)
        widgets.append(widget)
        return widget

    def wait(condition):
        timeout = time.monotonic() + 4
        while not condition():
            app.processEvents()
            time.sleep(0.01)
            assert time.monotonic() < timeout

    yield register, wait
    for widget in reversed(widgets):
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_legacy_and_optional_absent_do_not_block_qt(status):
    assert not status.ok
    report = readiness.assess(status)
    assert all(item.ready for item in report.steps)
    assert not report.caliscope and not report.download
    assert "customtkinter" not in report.detail


def test_checklist_local_model_absent_and_no_silent_download(status, monkeypatch):
    monkeypatch.setattr(readiness, "check_environment", lambda: status)
    monkeypatch.setattr(readiness.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))

    def missing(download):
        assert download is False
        raise FileNotFoundError("a.onnx")

    monkeypatch.setattr(readiness, "ensure_live_models", missing)
    report = readiness.inspect_local()
    assert report.download and "a.onnx" in report.detail
    assert [s.key for s in report.steps if not s.ready] == ["models"]


def test_model_verification_failures_never_offer_overwrite(status, monkeypatch):
    monkeypatch.setattr(readiness, "check_environment", lambda: status)
    monkeypatch.setattr(readiness.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))

    def invalid(download):
        assert download is False
        raise ValueError("模型校验失败")

    monkeypatch.setattr(readiness, "ensure_live_models", invalid)
    report = readiness.inspect_local()
    assert not report.download and not report.steps[2].ready


def test_engine_import_required_for_ready_status(status, monkeypatch):
    monkeypatch.setattr(readiness, "check_environment", lambda: status)
    monkeypatch.setattr(
        readiness.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="No RTMLib")
    )
    monkeypatch.setattr(readiness, "ensure_live_models", lambda download: None)
    report = readiness.inspect_local()
    assert not report.steps[0].ready and "No RTMLib" in report.detail


def test_required_components_grouped_by_task(status):
    status.ffprobe_path = None
    status.opensim_version = None
    status.plotly_version = None
    report = readiness.assess(status)
    problems = {s.key: s.text for s in report.steps if not s.ready}
    assert sorted(problems) == ["engine", "report", "video"]
    assert "FFprobe" in problems["video"] and "OpenSim" in problems["engine"]


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness, "HOME", tmp_path)
    monkeypatch.delenv("MOTIONLAB_CPU", raising=False)
    return SimpleNamespace(
        gpu_status="ONNX 1.23.2 · CUDA 已加载",
        busy=False,
        workspace=None,
        message=lambda s: None,
        install=lambda b: None,
        get_models=lambda: None,
        configure_cuda=lambda: None,
        cpu_changed=lambda e: None,
    )


def test_environment_actions_track_status_without_global_task(status, ui, monkeypatch, host):
    register, wait = ui
    actions = []
    host.get_models = lambda: actions.append("download")
    result = readiness.assess(status, "missing", download=True)
    monkeypatch.setattr(readiness, "inspect_local", lambda: result)
    pane = register(readiness.ReadinessPage(host))
    pane.show()
    wait(lambda: pane._job is None)
    assert "3 / 4" in pane.total.text() and pane.prepare.isVisible()
    assert pane.kineo.isEnabled() and pane.force.isEnabled() and not pane.cuda.isEnabled()
    assert not {"人体自标定", "受力估算", "打开数据目录"} & {b.text() for b in pane.findChildren(QPushButton)}
    assert {
        "kineo.check",
        "kineo.remove",
        "force.check",
        "force.import",
        "force.remove",
        "cuda.check",
        "cuda.remove",
    } <= pane.actions.keys()
    pane.prepare.trigger()
    assert actions == ["download"] and host.busy is False
    pane.more.click()
    assert host.environment_log.isVisible()
    result = readiness.assess(status)
    host.workspace = object()
    host.batch = False
    host.trial = None
    pane.refresh()
    wait(lambda: pane._job is None)
    assert not pane.prepare.isVisible() and pane.cuda.isEnabled() and pane.kineo.isEnabled()
    assert pane.force.isEnabled()
    assert "4 / 4" in pane.total.text()


def test_gpu_preference_distinguishes_pending_switch_from_loaded_backend(ui, host, monkeypatch):
    register, _ = ui
    # A verified setup must have installed the extension, even on CPU-only test machines.
    monkeypatch.setattr(readiness.components, "installed", lambda key: key == "cuda")
    pane = register(readiness.ReadinessPage(host))
    pane.update_gpu()
    assert "CUDA 已加载" in host.cuda_label.text()
    host.cpu_only.click()
    assert "CPU" in host.cuda_label.text() and "重启" in host.cuda_label.text()
    host.cpu_only.click()
    assert "CUDA 已加载" in host.cuda_label.text()
    pane.update_gpu(verified=True)
    pane._optional()
    assert "试算通过" in host.cuda_label.text() and "重启" in host.cuda_label.text()

    (readiness.HOME / "cpu-only").touch()
    host.gpu_status = "已选 CPU"
    pane = register(readiness.ReadinessPage(host))
    pane.update_gpu()
    assert host.cpu_only.isChecked() and "仅使用 CPU" == host.cuda_label.text()
    host.cpu_only.click()
    assert "重启后检测 CUDA" in host.cuda_label.text()


def test_explicit_cpu_launch_setting_prevents_cuda_setup(status, ui, host, monkeypatch):
    monkeypatch.setenv("MOTIONLAB_CPU", "1")
    register, _ = ui
    pane = register(readiness.ReadinessPage(host))
    pane._display(readiness.assess(status), "")
    assert not pane.cuda.isEnabled()
    assert host.cpu_only.isChecked() and not host.cpu_only.isEnabled()
    assert "仅用 CPU" in host.cuda_label.text()


def test_enumerator_does_not_probe_video_streams(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("must not activate capture"))

    def fake(args, **opts):
        assert "pose2sim_pipeline_gui.lab_devices" in args
        assert opts["timeout"] > 0
        return SimpleNamespace(returncode=0, stdout=json.dumps([dict(index=0, name="相机", identity="id")]))

    monkeypatch.setattr(devices.subprocess, "run", fake)
    assert devices.list_video_devices() == [devices.VideoDevice(0, "相机", "id")]


def test_list_and_select_no_open_duplicate_or_url_changes(ui, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("must not activate capture"))
    register, wait = ui
    d = [devices.VideoDevice(0, "USB", "a"), devices.VideoDevice(1, "USB", "b")]
    monkeypatch.setattr(devices, "list_video_devices", lambda: d)
    addr = register(QPlainTextEdit("rtsp://example.invalid/sample"))
    picker = register(devices.DevicePicker(None, addr))
    picker.show()
    wait(lambda: picker._scan is None)
    assert addr.toPlainText() == "rtsp://example.invalid/sample"
    picker.add_btn.click()
    picker.add_btn.click()
    assert picker.add_btn.isEnabled() is False
    assert addr.toPlainText() == "rtsp://example.invalid/sample\n0\n1"
    assert picker.capture_sources() == (
        "rtsp://example.invalid/sample",
        str(cv2.CAP_MSMF),
        str(cv2.CAP_MSMF + 1),
    )
    picker.add()
    assert len(picker.capture_sources()) == 3
    # Same display name, different hardware id. Do not silently change the calibration mapping.
    d[0] = devices.VideoDevice(0, "USB", "c")
    picker.refresh_btn.click()
    wait(lambda: picker._scan is None)
    with pytest.raises(ValueError, match="核对编号"):
        picker.capture_sources()
    addr.setPlainText("1")
    assert picker.capture_sources() == (str(cv2.CAP_MSMF + 1),)
    addr.clear()
    addr.setPlainText("2")
    assert picker.capture_sources() == ("2",)


def test_no_cameras_keeps_manual_sources_available(ui, monkeypatch):
    register, wait = ui
    monkeypatch.setattr(devices, "list_video_devices", lambda: [])
    addr = register(QPlainTextEdit("0\nrtsp://example.invalid/stream"))
    picker = register(devices.DevicePicker(None, addr))
    picker.show()
    wait(lambda: picker._scan is None)
    assert not picker.add_btn.isEnabled()
    assert picker.capture_sources() == ("0", "rtsp://example.invalid/stream")

    def failed():
        raise OSError("not available")

    monkeypatch.setattr(devices, "list_video_devices", failed)
    picker.refresh()
    wait(lambda: picker._scan is None)
    assert picker.warning.isVisible()
    assert picker.capture_sources() == ("0", "rtsp://example.invalid/stream")


def test_kineo_prerequisites_and_context_help(ui, tmp_path, monkeypatch):
    register, _ = ui
    project = tmp_path / "trial"
    (project / "videos").mkdir(parents=True)
    for name in ("KINEO", "MOGE"):
        folder = tmp_path / name
        (folder / name.lower()).mkdir(parents=True)
        monkeypatch.setattr(runtime, name, folder)
    for name in ("PYTHON", "MODEL"):
        path = tmp_path / name
        path.touch()
        monkeypatch.setattr(runtime, name, path)
    host = register(QWidget())
    visited = []
    host.open_video = lambda: visited.append("video")
    panel = KineoPanel(project, host)
    assert not panel.start_btn.isEnabled() and "导入录像" in panel.status.text()
    assert len([b for b in panel.findChildren(QPushButton) if b.objectName() == "help"]) >= 5
    panel.video_btn.click()
    assert visited == ["video"]
    for camera in ("cam01", "cam02"):
        (project / "videos" / (camera + ".mp4")).touch()
    panel.set_project(project)
    assert not panel.intrinsics.model().item(1).isEnabled() and not panel.poses.model().item(1).isEnabled()
    for text in ("nan", "inf", "-1", "0", ""):
        panel.distance.setText(text)
        assert not panel.start_btn.isEnabled()
    panel.distance.setText("2.25")
    assert panel.start_btn.isEnabled()
    cal = project / "calibration/calib.toml"
    cal.parent.mkdir()
    cal.touch()
    for camera in ("cam01", "cam02"):
        folder = project / "pose-sync" / (camera + "_json")
        folder.mkdir(parents=True)
        (folder / "1.json").touch()
    panel.set_project(project)
    assert panel.intrinsics.model().item(1).isEnabled() and panel.poses.model().item(1).isEnabled()
    runtime.MODEL.unlink()
    panel.set_project(project)
    assert not panel.start_btn.isEnabled()
    panel.intrinsics.setCurrentIndex(1)
    assert panel.start_btn.isEnabled()
    panel.set_project(tmp_path / "different")
    assert not panel.distance.text() and not panel.start_btn.isEnabled()


def immediate_job(work, done, finally_=None, cancel=None):
    try:
        done(work(lambda _: None))
    finally:
        if finally_:
            finally_()


def test_environment_navigation_probes_once_per_window(ui, status, monkeypatch, tmp_path):
    from pose2sim_pipeline_gui import desktop, paths

    register, wait = ui
    calls = []
    monkeypatch.setattr(desktop, "ensure_workspace", lambda: None)
    monkeypatch.setattr(desktop, "PROJECTS_DIR", tmp_path)
    monkeypatch.setattr(desktop, "list_projects", lambda: [])
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    monkeypatch.setattr(readiness, "inspect_local", lambda: calls.append("base") or readiness.assess(status))
    monkeypatch.setattr(readiness.components, "installed", lambda key: True)
    monkeypatch.setattr(
        readiness.components, "diagnose", lambda *_: pytest.fail("automatic optional component probe")
    )
    for i in (1, 2):
        root = tmp_path / str(i)
        # The directory watcher also loads the workspace-local position index.
        for key, folder in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            monkeypatch.setattr(paths, key, root / folder)
        monkeypatch.setattr(desktop, "WORKSPACE_ROOT", root)
        monkeypatch.setattr(readiness, "WORKSPACE_ROOT", root)
        window = register(desktop.LabWindow())
        window.show()
        window.environment_log.setPlainText("不以详情内容判断是否检查过")
        assert len(calls) == i - 1
        window.nav[0].click()
        wait(lambda: window.readiness._job is None)
        assert len(calls) == i and str(root) in window.environment_log.toPlainText()
        window.environment_log.clear()
        for section in (1, 0, 0, 1, 0):
            window.nav[section].click()
            assert window.readiness._job is None
        assert len(calls) == i and window.readiness.states["engine"].text() == "可用"
        window.close()


def test_base_change_invalidates_without_silent_rescan(ui, host, status, monkeypatch):
    register, wait = ui
    stamp = [0]
    checks = []
    monkeypatch.setattr(readiness, "inspect_local", lambda: checks.append(1) or readiness.assess(status))
    p = register(readiness.ReadinessPage(host))
    monkeypatch.setattr(p, "_base_files", lambda: stamp[0])
    p.show()
    wait(lambda: p._job is None)
    assert p.states["engine"].text() == "可用"
    host.workspace = object()  # selecting a trial within the same workspace
    p.hide()
    p.show()
    assert p._job is None and p.states["engine"].text() == "可用"
    p.hide()
    stamp[0] += 1
    p.show()
    assert p.states["engine"].text() == "未核验" and not p.cuda.isEnabled()
    assert "已变化" in p.summary.text() and "已变化" in host.environment_log.toPlainText()
    p.poll_changes()
    assert p._job is None and len(checks) == 1
    p.actions["engine.check"].trigger()
    wait(lambda: p._job is None)
    assert len(checks) == 2 and p.states["engine"].text() == "可用"
    stamp[0] += 1
    p.poll_changes()
    assert p._job is None and p.states["engine"].text() == "未核验"


@pytest.mark.parametrize("failure", [True, False])
def test_failed_or_obsolete_base_check_does_not_loop_or_keep_green(ui, host, status, monkeypatch, failure):
    register, wait = ui
    attempts = []
    stamp = [1]

    def inspect():
        attempts.append(1)
        if len(attempts) == 1:
            if failure:
                raise OSError("broken")
            stamp[0] = 2
        return readiness.assess(status)

    monkeypatch.setattr(readiness, "inspect_local", inspect)
    p = register(readiness.ReadinessPage(host))
    monkeypatch.setattr(p, "_base_files", lambda: stamp[0])
    p.show()
    wait(lambda: p._job is None)
    assert p.states["engine"].text() == ("异常" if failure else "未核验")
    p.hide()
    p.show()
    assert p._job is None and len(attempts) == 1
    p.refresh()  # maintenance calls this explicitly even after a prior probe
    wait(lambda: p._job is None)
    assert p.states["engine"].text() == "可用" and len(attempts) == 2


def test_cpu_session_does_not_test_cuda_until_restart(ui, host, status, monkeypatch):
    register, _ = ui
    host.run_task = immediate_job
    (readiness.HOME / "cpu-only").touch()
    monkeypatch.setattr(readiness.components, "installed", lambda key: key == "cuda")
    monkeypatch.setattr(readiness, "inspect_local", lambda: readiness.assess(status))
    monkeypatch.setattr(readiness.components, "diagnose", lambda *_: pytest.fail("unexpected GPU check"))
    p = register(readiness.ReadinessPage(host))
    p._display(readiness.assess(status), "")
    host.cpu_only.setChecked(False)
    p.check_one("cuda")
    p.full_check()
    assert not p.actions["cuda.check"].isEnabled()
    assert p.states["cuda"].text() == "待重启"


def test_component_check_in_place_without_project(ui, host, status, monkeypatch):
    register, _ = ui
    host.run_task = immediate_job
    c = readiness.components
    monkeypatch.setattr(readiness, "inspect_local", lambda: readiness.assess(status))
    monkeypatch.setattr(c, "installed", lambda key: True)
    seen = []

    def run(key, log, stop):
        seen.append(key)
        return c.Diagnostic(key, True, f"{key} OK")

    monkeypatch.setattr(c, "diagnose", run)
    pane = register(readiness.ReadinessPage(host))
    pane._display(readiness.assess(status), "")
    pane.retry.click()
    assert seen == ["kineo", "force", "cuda"]
    assert pane.labels["kineo"].text().startswith("kineo OK")
    host.cpu_only.setChecked(True)
    seen.clear()
    pane.retry.click()
    assert seen == ["kineo", "force"]
    assert not pane.actions["cuda.check"].isEnabled()
    pane.actions["force.check"].trigger()
    assert seen[-1] == "force"
    assert "force OK" in host.environment_log.toPlainText()


def test_component_remove_requires_confirmation_and_resets_consumers(ui, host, status, monkeypatch, tmp_path):
    register, _ = ui
    host.run_task = immediate_job
    c = readiness.components
    confirmations = []
    removed = []
    signals = []
    approved = False
    plan = c.Removal("kineo", tmp_path / "tools/kineo-env", (1, 2, 3))

    def request(owner, title, message):
        confirmations.append(message)
        return approved

    monkeypatch.setattr(readiness, "confirm", request)
    monkeypatch.setattr(c, "removal_target", lambda key: plan)
    monkeypatch.setattr(c, "remove_runtime", removed.append)
    pane = register(readiness.ReadinessPage(host))
    pane._display(readiness.assess(status), "")
    pane.component_changed.connect(lambda *args: signals.append(args))
    pane.actions["kineo.remove"].trigger()
    assert not removed and not signals and str(plan.path) in confirmations[0]
    approved = True
    pane.actions["kineo.remove"].trigger()
    assert removed == [plan] and signals == [("kineo", None)]


def test_force_uses_external_guard_from_menu_and_feature(ui, host, monkeypatch):
    register, _ = ui
    host.run_task = immediate_job
    c = readiness.components
    captured = []
    monkeypatch.setattr(readiness, "confirm", lambda *_: True)
    monkeypatch.setattr(c, "external_force", lambda: True)
    monkeypatch.setattr(c, "validate_install", lambda _: None)
    monkeypatch.setattr(c.force, "install_forcepose", lambda *args, **kwargs: captured.append(kwargs))
    monkeypatch.setattr(c, "diagnose", lambda *args: c.Diagnostic("force", True, "OK"))
    pane = register(readiness.ReadinessPage(host))
    pane._optional()
    assert not pane.actions["force.remove"].isEnabled()
    pane.actions["force.install"].trigger()
    pane.install_force(False)
    assert captured == [{"allow_install_components": False}] * 2


def test_unverified_missing_running_and_changed_are_distinct(host, ui, status, monkeypatch, tmp_path):
    register, _ = ui
    c = readiness.components
    weight = tmp_path / "weight.bin"
    monkeypatch.setattr(c.force, "WEIGHTS_PATH", weight)
    monkeypatch.setattr(c, "installed", lambda key: key != "kineo")
    panel = register(readiness.ReadinessPage(host))
    panel._display(readiness.assess(status), "")
    assert panel.icons["force"].accessibleName() == "缺失"
    assert panel.icons["kineo"].accessibleName() == "缺失"
    assert panel.icons["cuda"].accessibleName() == "未核验"
    assert all(k + ".check" in panel.actions for k in panel.icons)
    weight.write_bytes(b"model")
    panel._optional()
    assert panel.icons["force"].accessibleName() == "未核验"
    host.run_task = lambda *args, **kwargs: None
    panel.check_one("force")
    assert panel.icons["force"].accessibleName() == "检查中"
    panel._record(c.Diagnostic("force", True, "ok"))
    assert panel.icons["force"].accessibleName() == "可用"
    weight.write_bytes(b"changed")
    panel._optional()
    assert panel.icons["force"].accessibleName() == "未核验"
    assert "ok" not in host.environment_log.toPlainText().splitlines()[-1]
    panel._record(c.Diagnostic("force", False, "failed"))
    assert panel.icons["force"].accessibleName() == "异常"
    assert panel.icons["force"].toolTip() == panel.labels["force"].toolTip()


def test_full_check_interruption_drops_prior_results(host, ui, status, monkeypatch):
    register, _ = ui
    c = readiness.components
    monkeypatch.setattr(c, "installed", lambda key: True)
    panel = register(readiness.ReadinessPage(host))
    panel._display(readiness.assess(status), "")
    panel._record(c.Diagnostic("kineo", True, "verified"))

    def abort(work, done, finally_, cancel):
        assert panel.icons["kineo"].accessibleName() == "检查中"
        cancel()
        finally_()

    host.run_task = abort
    panel.full_check()
    assert panel.icons["kineo"].accessibleName() == "未核验"
    assert panel.icons["engine"].accessibleName() != "可用"
    assert "verified" not in host.environment_log.toPlainText()


def test_broken_component_is_not_treated_as_missing(status):
    status.opensim_version = None
    status.opensim_error = "ImportError: DLL load failed"
    status.report_error = "ImportError: cannot load pandas"
    report = readiness.assess(status, video_error="ffprobe failed")
    assert {x.key for x in report.steps if x.abnormal} == {"engine", "video", "report"}
    assert "DLL load failed" in report.detail and "ffprobe failed" in report.detail


def test_changed_during_probe_and_cpu_fallback_are_not_verified(ui, host, status, monkeypatch, tmp_path):
    register, _ = ui
    c = readiness.components
    weight = tmp_path / "weight.bin"
    weight.write_bytes(b"old")
    monkeypatch.setattr(c.force, "WEIGHTS_PATH", weight)
    monkeypatch.setattr(c, "installed", lambda key: True)
    p = register(readiness.ReadinessPage(host))
    p._display(readiness.assess(status), "")
    assert "验证推理" in p.labels["cuda"].text()
    p._begin(("force",))
    weight.write_bytes(b"updated")
    p._record(c.Diagnostic("force", True, "ok"))
    assert p.states["force"].text() == "未核验"
    host.gpu_status = "CUDA 加载失败 · test"
    p.update_gpu()
    assert p.states["cuda"].text() == "异常"

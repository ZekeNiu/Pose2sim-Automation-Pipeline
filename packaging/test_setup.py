"""Exercise the actual installer without changing shell shortcuts or the registry."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib

from runtime import APPS, OUT, ROOT

SETUP = OUT / "MotionLab-Setup-x64.exe"


def isolated_env(root: Path, install: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "VIRTUAL_ENV", "QT_PLUGIN_PATH", "TORCH_HOME"):
        env.pop(key, None)
    for key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMP", "TEMP", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        (root / key).mkdir(exist_ok=True)
        env[key] = str(root / key)
    windows = Path(os.environ["SystemRoot"])
    env.update(
        PATH=os.pathsep.join([str(windows / "System32"), str(windows)]),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        POSE2SIM_GUI_PYTHON=str(install / "runtime/python.exe"),
        POSE2SIM_WORKSPACE=str(root / "家庭 项目"),
        POSE2SIM_INSTALL_ROOT=str(install),
    )
    return env


def main() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Keep the extracted installation")
    parser.add_argument(
        "--portable", action="store_true", help="Keep a tested installation under MotionLab-Local/apps"
    )
    parser.add_argument("--model-home", type=Path, help="Run the sample using an existing, verified TORCH_HOME")
    parser.add_argument(
        "--portable-name", default=f"MotionLab-{version}",
        help="New directory under MotionLab-Local/apps (default: %(default)s)"
    )
    args = parser.parse_args()
    if Path(args.portable_name).name != args.portable_name or args.portable_name in {"", ".", ".."}:
        parser.error("Expected one new directory name under MotionLab-Local/apps")
    if args.keep:
        verify_setup(args, Path(tempfile.mkdtemp(prefix="qa-", dir=OUT)))
        return
    # The portable application is outside this scratch workspace.
    # Only the freshly created, private test directory is disposable.
    with tempfile.TemporaryDirectory(prefix="qa-", dir=OUT) as scratch:
        root = Path(scratch).resolve()
        if root.parent != OUT.resolve() or not root.name.startswith("qa-"):
            raise RuntimeError("Unexpected setup test directory")
        verify_setup(args, root)


def verify_setup(args, root: Path) -> None:
    if args.portable:
        APPS.mkdir(exist_ok=True, parents=True)
    install = APPS / args.portable_name if args.portable else root / "MotionLab 桌面"
    if install.exists():
        raise FileExistsError(f"Please preserve the existing portable copy: {install}")
    env = isolated_env(root, install)
    print("Test root", root, flush=True)
    # NSIS requires /D and _?= as the last, unquoted argument, including spaces.
    command = f'"{SETUP}" /S /PORTABLE /D={install}'
    subprocess.run(command, env=env, check=True, timeout=480)
    if not (install / ".portable").is_file():
        raise RuntimeError("The non-registering install mode was not applied")
    from build import app_files
    files = app_files(preview=False)
    for name, source in files.items():
        target = install / name
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Installed file missing or changed: {name}")
    print(f"Verified {len(files)} application files including the anatomical atlas", flush=True)
    for topic in (
        "MotionLab使用说明",
        "手机采集",
        "安装与迁移",
        "实时分析",
        "实时手机采集",
        "实时空间标定",
        "实时运动数据",
        "Kineo说明",
        "校准集成与维护",
        "ForcePose接入说明",
        "标点校对",
        "关节指标",
    ):
        if not (install / "docs" / f"{topic}.md").read_text(encoding="utf-8").strip():
            raise RuntimeError(f"Missing help topic: {topic}")
    if subprocess.run(command, env=env, timeout=60).returncode == 0:
        raise RuntimeError("Setup accepted a nonempty destination")
    result = subprocess.run([install / "MotionLab.exe", "--check"], cwd=root, env=env, timeout=240)
    print((root / "LOCALAPPDATA/MotionLab/launch.log").read_text(encoding="utf-8"), flush=True)
    result.check_returncode()
    python = install / "runtime/python.exe"
    subprocess.run([python, "-IB", "-m", "pip", "check"], env=env, cwd=root, timeout=120, check=True)
    env.pop("QT_QPA_PLATFORM", None)
    env["PATH"] = os.pathsep.join(
        [
            str(install / path)
            for path in (
                "bin",
                "runtime",
                "runtime/DLLs",
                "runtime/Lib/opensim",
                "runtime/Lib/site-packages/PySide6",
            )
        ]
        + [env["PATH"]]
    )
    subprocess.run([python, "-Bs", "-c", WINDOW_CHECK], env=env, cwd=install, check=True, timeout=180)
    if args.model_home:
        env.update(TORCH_HOME=str(args.model_home.resolve()), MPLBACKEND="Agg")
        subprocess.run([python, "-Bs", "-c", DEMO_CHECK], env=env, cwd=install, check=True, timeout=1200)
    if args.keep or args.portable:
        print("Portable copy verified:", install / "MotionLab.exe")
        return
    extra = install / "保留文件.txt"
    extra.write_text("untouched", encoding="utf-8")
    subprocess.run(f'"{install / "Uninstall.exe"}" /S _?={install}', env=env, cwd=root, timeout=360, check=True)
    if (
        (install / "MotionLab.exe").exists()
        or (install / "runtime").exists()
        or any((install / name).exists() for name in files)
        or extra.read_text() != "untouched"
    ):
        raise RuntimeError("Uninstall did not preserve the expected files")
    project = Path(env["POSE2SIM_WORKSPACE"]) / "projects/MotionLab_Demo"
    if not (project / "Config.toml").exists() or not (project / "videos/cam01.mp4").exists():
        raise RuntimeError("Demo workspace was changed by uninstall")
    print("Install, app startup, workspace and uninstall checks passed")


WINDOW_CHECK = """
from caliscope.gui.main_widget import MainWindow
from PySide6.QtWidgets import QApplication, QPushButton
from pose2sim_pipeline_gui import desktop, lab_trial_view, project_folders, trial_group
from pose2sim_pipeline_gui.lab_projects import demo_project
app = QApplication([])
desktop.style(app)
window = desktop.LabWindow()
from PySide6.QtCore import Qt
window.setAttribute(Qt.WA_DontShowOnScreen)
window.show()
app.processEvents()
assert not any(page.isEnabled() for page in window.nav[2:])
window.go(0)
app.processEvents()
assert window.save_button.isHidden() and window.open_folder.isHidden()
assert all(b.menu() for b in window.readiness.managers.values())
assert [b.text() for b in window.sections] == ["处理录像", "查看运动", "估算受力", "查看报告"]
assert window.pages.currentIndex() == 0
import time
start = time.monotonic()
while window.readiness._job is not None and time.monotonic() - start < 60:
    app.processEvents()
    time.sleep(.016)
assert window.readiness._job is None
for key in ("engine", "report", "video", "caliscope"):
    assert window.readiness.states[key].text() == "可用", window.environment_log.toPlainText()
assert window.readiness.states["models"].text() == "缺失"
assert window.readiness.actions["models.install"].isVisible()
project = demo_project()
window.choose_name(project.name)
assert window.titles == ["环境", "项目", "机位", "视频", "校准", "分析", "结果"]
for i in range(1, 7):
    window.go(i)
    app.processEvents()
    assert window.pages.currentIndex() == i
    if i == desktop.Page.CALIBRATION:
        window.setup.cal_choices[2].click()
        assert window.setup.kineo.intrinsics.findData("board") >= 0
        window.setup.cal_choices[0].click()
assert window.pages.count() == 7
assert len(list((project.project_dir / 'videos').glob('*.mp4'))) == 4
from pose2sim_pipeline_gui.trial_recordings import create_retake, inspect_sheet, read_sheet
from pose2sim_pipeline_gui.workspace import ProjectWorkspace
import subprocess
trial = ProjectWorkspace("双机位试拍")
trial.create()
clips = []
for index in (2, 1):
    clip = trial.project_dir.parent.parent / f"设备{index}" / "同名.mp4"
    clip.parent.mkdir()
    source = project.project_dir / "videos" / f"cam{index:02d}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-frames:v", "5",
                    "-map", "0:v:0", "-c:v", "copy", str(clip)], check=True)
    clips.append(clip)
window.choose_name(trial.name)
window.go(desktop.Page.LAYOUT)
window.placement.continue_button.click()
assert window.pages.currentIndex() == desktop.Page.VIDEO
assert len(read_sheet(trial.project_dir).plan) == 2
window.devices_btn.click()
app.processEvents()
assert window.mobile.isVisible() and window.mobile.add.isEnabled()
assert not window.mobile.main.isEnabled() and len(window.mobile.tiles) == 2
assert not window.mobile.control.link.loop
window.video_mode(0)
app.processEvents()
assert window.video.isVisible()
print("OK isolated mobile capture page and return to imported recordings")
window.open_monitor()
app.processEvents()
assert window.monitor.isVisible() and not window.monitor.session.views
assert not window.monitor.session.busy and not window.monitor.save_video.isChecked()
window.monitor.close()
app.processEvents()
assert not window.monitor.isVisible()
print("OK isolated quick monitor, no recording or camera selected")
errors = []
window.alert = errors.append
def settle():
    deadline = time.monotonic() + 30
    while window.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert not window.busy and not errors, errors

window.video.add_files(clips)
app.processEvents()
editor = window.video.editor
assert editor and editor.isVisible() and not editor.isWindow()
assert [r.camera for r in editor.items] == [0, 0]
assert editor.save.isEnabled() and editor.save.text() == "确认同次拍摄并暂存"
assert all("设备" in tile.caption.text() for tile in window.video.tiles)
window.video.tiles[0].picker.setCurrentIndex(2)
editor.order.click()
assert editor.save.isEnabled() and editor.save.text() == "确认同次拍摄并分配"
editor.save.click()
settle()
assert not window.video.editor and len(window.video.tiles) == 2
assert not any(b.text() in ("新增试次", "再拍一次", "编辑机位") for b in window.findChildren(QPushButton))
sheet = read_sheet(trial.project_dir)
assert inspect_sheet(trial.project_dir, sheet, verify=True).complete
assert [row.camera for row in sheet.recordings] == [2, 1]
second = create_retake(trial, "第二次", "侧面遮挡")
window.choose_name(second.name)
assert "缺 2 路" in window.video.status.summary and "侧面遮挡" in window.video.history.menu().actions()[0].text()
window.video.history.menu().actions()[-1].trigger()
assert window.workspace.name == trial.name and window.video.status.complete
lab_trial_view.text_input = lambda *args, **kw: ("连续拍摄 02", True)
window.derive_project(trial.name)
settle()
assert window.workspace.name == "连续拍摄 02"
assert trial_group.info(window.workspace).parent_id == sheet.trial_id
assert window.video.sheet.plan == sheet.plan and not window.video.sheet.recordings
window.update_note("重新起跳")
project_folders.create_folder("训练")
project_folders.create_folder("训练/一组")
window.move_item(window.workspace.name, "训练/一组")
settle()
assert window.workspace.name == "训练/一组/连续拍摄 02"
window.reload_project()
assert window.video.note == "重新起跳" and not window.video.sheet.recordings
next(a for a in window.video.history.menu().actions() if "来源项目" in a.text()).trigger()
assert window.workspace.name == trial.name and window.video.status.complete
assert read_sheet(trial.project_dir) == sheet
print("Inline assignment, reverse same-name clips, linked retake and nested project move passed")
window.close()
app.processEvents()
print("Desktop created, Demo_SinglePerson loaded, Caliscope GUI imported")
"""


DEMO_CHECK = """
from pose2sim_pipeline_gui.live_models import ensure_live_models
from pose2sim_pipeline_gui.paths import OUTPUTS_DIR, PROJECTS_DIR
from pose2sim_pipeline_gui.runner import PipelineRunner
import opensim
ensure_live_models(download=False)
demo = PROJECTS_DIR / "MotionLab_Demo"
print('Running installed offline demo', demo, flush=True)
result = PipelineRunner().run_all(demo, False)
if not result.ok:
    raise RuntimeError('\\n'.join(result.tail_lines))
motion = next((demo / "kinematics").glob("*.mot"))
table = opensim.TimeSeriesTable(str(motion))
assert table.getNumRows() > 0 and table.getNumColumns() > 0
print("MOT rows", table.getNumRows(), "columns", table.getNumColumns())
for ext in ("html", "xlsx"):
    report = next((OUTPUTS_DIR / demo.name / "reports").glob("*." + ext))
    assert report.stat().st_size > 0
    print(report.name, report.stat().st_size)
"""


if __name__ == "__main__":
    main()

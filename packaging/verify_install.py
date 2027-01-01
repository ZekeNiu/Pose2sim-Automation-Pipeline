"""Offline install check. Does not open a camera or a user project."""

from importlib import import_module, metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main() -> None:
    home = Path(os.environ["POSE2SIM_INSTALL_ROOT"])
    runtime = home / "runtime"
    if Path(sys.executable) != runtime / "python.exe" or Path.cwd() != home:
        raise RuntimeError("启动目录或解释器错误")
    from pose2sim_pipeline_gui import paths

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    for module in (
        "cryptography.x509", "segno", "ssl", "PySide6.QtWidgets", "PySide6.QtSvg", "PySide6.QtSvgWidgets", "PySide6.Qt3DExtras",
        "PySide6.QtOpenGLWidgets", "PySide6.QtOpenGL",
        "numpy", "cv2", "onnxruntime", "openvino", "rtmlib", "av", "caliscope.gui.main_widget",
        "customtkinter", "opensim", "Pose2Sim.Pose2Sim", "Pose2Sim.calibration",
        "Pose2Sim.poseEstimation", "Pose2Sim.kinematics", "plotly", "openpyxl",
    ):
        loaded = import_module(module)
        if not Path(loaded.__file__).resolve().is_relative_to(runtime):
            raise RuntimeError(f"{module} 未使用内置运行时")
        print(f"OK {module}", flush=True)
    from PySide6.QtWidgets import QApplication, QWidget
    import cv2
    import opensim
    import Pose2Sim

    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.show()
    app.processEvents()
    window.close()
    model = Path(Pose2Sim.__file__).parent / "OpenSim_Setup" / "Model_Pose2Sim_muscles_flex.osim"
    opensim.Logger.removeFileSink()
    if opensim.Model(str(model)).getNumBodies() <= 0:
        raise RuntimeError("OpenSim 模型自检异常")
    demo = Path(Pose2Sim.__file__).parent / "Demo_SinglePerson"
    if not (demo / "Config.toml").is_file() or not hasattr(cv2, "aruco"):
        raise RuntimeError("缺少示例或 OpenCV ArUco")
    for n in range(1, 5):
        camera = cv2.VideoCapture(str(demo / "videos" / f"cam{n:02d}.mp4"))
        try:
            if not camera.read()[0]:
                raise RuntimeError(f"示例 cam{n:02d} 解码失败")
        finally:
            camera.release()
    for program in ("ffmpeg", "ffprobe"):
        exe = home / "bin" / f"{program}.exe"
        if Path(shutil.which(program) or ".") != exe:
            raise RuntimeError(f"未调用内置 {program}")
        subprocess.run([str(exe), "-version"], check=True, stdout=subprocess.DEVNULL)
    from pose2sim_pipeline_gui import desktop, environment
    from pose2sim_pipeline_gui.capture_link import _context
    from tempfile import TemporaryDirectory
    import segno

    with TemporaryDirectory() as scratch:
        _, pin = _context(Path(scratch))
        if not pin or _context(Path(scratch))[1] != pin or not segno.make(pin).symbol_size()[0]:
            raise RuntimeError("本地配对证书或二维码异常")
    print("OK mobile pairing (local only)", flush=True)

    if paths.WORKSPACE_ROOT != Path(os.environ["POSE2SIM_WORKSPACE"]).resolve():
        raise RuntimeError("工作区设置未生效")
    status = environment.check_environment()
    if not status.ok:
        raise RuntimeError(str(status.errors))
    print("OK", desktop.__name__, status.gpu_hint)
    print("Python", sys.version.split()[0], "Pose2Sim", metadata.version("pose2sim"),
          "OpenSim", opensim.__version__, "PySide6", metadata.version("PySide6"))
    from pose2sim_pipeline_gui.lab_atlas import ATLAS
    from pose2sim_pipeline_gui.lab_bone_atlas import load_bones
    from pose2sim_pipeline_gui.lab_learning import catalog
    for resource in (ATLAS, ATLAS.with_name("NOTICE.md"), ATLAS.with_name("learning_NOTICE.md")):
        if not resource.is_file():
            raise FileNotFoundError(resource)
    if not load_bones() or not catalog():
        raise ValueError("无法读取骨骼图谱或解剖学习资料")
    print("MotionLab install check passed", flush=True)


if __name__ == "__main__":
    main()

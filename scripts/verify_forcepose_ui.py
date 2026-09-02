"""Local visual smoke check. Reads project videos; writes only ignored QA images."""
import argparse
from pathlib import Path
import sys
import traceback
import ctypes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import customtkinter as ctk
from PIL import ImageGrab

from pose2sim_pipeline_gui.app import Pose2SimChineseApp
from pose2sim_pipeline_gui.paths import OUTPUTS_DIR
from pose2sim_pipeline_gui.workspace import ProjectWorkspace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="20260621test1")
    args = parser.parse_args()
    folder = OUTPUTS_DIR / "_forcepose_validation"
    folder.mkdir(parents=True, exist_ok=True)
    app = Pose2SimChineseApp()
    errors = []
    app.report_callback_exception = lambda *exc: errors.append("".join(traceback.format_exception(*exc)))
    app.workspace = ProjectWorkspace(args.project)
    app._open_forcepose()

    def screenshot(name, window=app):
        window.attributes("-topmost", True)
        window.update()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        picture = ImageGrab.grab(window=hwnd)
        if max(high - low for low, high in picture.getextrema()) < 20:
            errors.append(f"Blank window capture: {name}")
        picture.save(folder / name)
        window.attributes("-topmost", False)

    def help_capture():
        dialogs = [widget for widget in app.winfo_children() if isinstance(widget, ctk.CTkToplevel)]
        if dialogs:
            screenshot("help.png", dialogs[-1])
            dialogs[-1].destroy()
        app.after(300, finish)

    def high_dpi():
        ctk.set_widget_scaling(1.25)
        ctk.set_window_scaling(1.25)
        app.geometry("1100x720+20+20")
        app.after(500, lambda: screenshot("forcepose_125.png"))
        app.after(700, show_help)

    def show_help():
        from pose2sim_pipeline_gui.forcepose_ui import FORCEPOSE_HELP
        app.after(500, help_capture)
        app._show_scrollable_info("ForcePose 使用说明", FORCEPOSE_HELP)

    def regular():
        ctk.set_widget_scaling(1)
        ctk.set_window_scaling(1)
        app.geometry("1280x820+20+20")
        app.after(500, lambda: screenshot("forcepose_1280.png"))
        app.after(700, compact)

    def compact():
        app.geometry("1100x720+20+20")
        app.after(500, lambda: screenshot("forcepose_1100.png"))
        app.after(700, high_dpi)

    def finish():
        print("GUI callback errors:", len(errors))
        for error in errors:
            print(error)
        print("Screenshots:", folder)
        app.destroy()

    def wait_environment():
        if "正在检查" in app.forcepose_panel.env_label.cget("text"):
            app.after(500, wait_environment)
        else:
            regular()

    app.after(500, wait_environment)
    app.after(60000, app.destroy)
    app.mainloop()
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

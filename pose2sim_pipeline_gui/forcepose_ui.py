from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from .forcepose_bridge import (ForcePoseSettings, latest_result, list_forcepose_trials, load_settings,
                              result_is_current, run_forcepose, trial_videos)
from .forcepose_report import export_opensim_bundle
from .forcepose_runtime import ForcePoseCancelled, ForcePoseProcess, check_forcepose_environment, install_forcepose


FORCEPOSE_HELP = (
    "1. 先在“项目”页选择项目，并在“视频”页导入动作视频。\n\n"
    "2. 回到“运行 → 受力估算”。若项目含多个试次，先选本次试次，再点选一个机位。"
    "优先选择全身清楚、双腿不互相遮挡、镜头固定的画面。每次分析一个机位的一名受试者。\n\n"
    "3. 填写实际体重（kg）。分析开始和结束时间留空时使用完整资料；"
    "已同步姿态使用项目时间，未同步资料使用视频时间。\n\n"
    "4. 点击“开始受力估算”。程序会复用已有姿态；没有姿态时自动识别，不必先完成三维重建。"
    "首次使用需点击“安装 ForcePose 组件”，下载完成后可离线运行。\n\n"
    "5. 完成后点“查看受力报告”，查看左右两侧的垂直力，也可切换其他方向和单位。"
    "需要在 OpenSim 中使用时，点“导出 OpenSim 数据包”，模型、运动和力数据会自动整理在一起。\n\n"
    "6. 改变视频、体重、分析时间或模型后，请重新估算。运行时可点“取消”。\n\n"
    "曲线说明：\n"
    "- N 是牛顿；N/kg 是按体重归一化的力。软件使用你填写的体重换算。\n"
    "- 模型输入为 50 Hz 的二维姿态；短缺口最多插值 0.1 秒，长缺口分段处理。"
    "每段至少需约 1.6 秒连续有效姿态；片段首尾使用边界补帧。\n"
    "- 左右曲线沿用官方两块测力台的通道定义；水平分量保留模型坐标，未自动配准到项目地面坐标。\n"
    "- 官方研究主要验证深蹲和跳跃。其他动作可以运行，实际准确性需要验证。\n"
    "- 当前输出为六路估算力，压力中心和接触力矩不在这个模型的输出中。\n\n"
    "遇到问题：\n"
    "- 检测到多人：换用单人画面。\n"
    "- 有效画面不足：扩大时间范围，或选择遮挡更少的机位。\n"
    "- 官方模型下载失败：稍后重试，或点击“使用已下载的官方模型”。"
)


class ForcePosePanel(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self.events = queue.Queue()
        self.busy = False
        self.ready = False
        self.process = None
        self.trial: Path | None = None
        self.trials: dict[str, Path] = {}
        self.result = None
        self.result_check = 0
        self.images = []
        self.camera_var = ctk.StringVar(value="")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        content = ctk.CTkScrollableFrame(self, fg_color="transparent")
        content.grid(row=0, column=0, sticky="nsew")
        content.grid_columnconfigure(0, weight=1)
        header = ctk.CTkFrame(content, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(6, 8))
        header.grid_columnconfigure(0, weight=1)
        self.project_label = ctk.CTkLabel(header, text="请先选择项目", anchor="w", justify="left", wraplength=600,
                                        font=ctk.CTkFont(size=17, weight="bold"))
        self.project_label.grid(row=0, column=0, sticky="w")
        info_button = app._info_button(header, "ForcePose 使用说明", FORCEPOSE_HELP)
        info_button.configure(command=lambda: app._show_scrollable_info("ForcePose 使用说明", FORCEPOSE_HELP))
        info_button.grid(row=0, column=1, padx=8)
        self.refresh_button = ctk.CTkButton(header, text="刷新资料", width=100, command=self.refresh)
        self.refresh_button.grid(row=0, column=2)
        self.trial_box = ctk.CTkComboBox(content, values=["请选择项目"], state="readonly", command=self._select_trial)
        self.trial_box.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.cameras_frame = ctk.CTkFrame(content, fg_color="transparent")
        self.cameras_frame.grid(row=2, column=0, sticky="ew")
        for column in range(4):
            self.cameras_frame.grid_columnconfigure(column, weight=1, uniform="cameras")
        fields = ctk.CTkFrame(content, fg_color="transparent")
        fields.grid(row=3, column=0, sticky="ew", pady=12)
        self.entries = []
        for column, (label, placeholder) in enumerate([( "本次体重（kg）", "请输入实际体重"),
                                                       ("开始时间（秒）", "留空使用完整范围"),
                                                       ("结束时间（秒）", "留空使用完整范围")]):
            fields.grid_columnconfigure(column, weight=1)
            ctk.CTkLabel(fields, text=label, anchor="w").grid(row=0, column=column, sticky="w")
            entry = ctk.CTkEntry(fields, placeholder_text=placeholder)
            entry.grid(row=1, column=column, sticky="ew", padx=(0, 12))
            entry.bind("<KeyRelease>", lambda _event: self._invalidate())
            self.entries.append(entry)
        self.mass_entry, self.start_entry, self.end_entry = self.entries
        self.env_label = ctk.CTkLabel(content, text="正在检查 ForcePose 组件…", anchor="w", text_color="#59636c")
        self.env_label.grid(row=4, column=0, sticky="ew")
        install_row = ctk.CTkFrame(content, fg_color="transparent")
        install_row.grid(row=5, column=0, sticky="ew", pady=(4, 10))
        self.install_button = ctk.CTkButton(install_row, text="安装 ForcePose 组件", command=self.install)
        self.install_button.pack(side="left", padx=(0, 10))
        self.local_button = ctk.CTkButton(install_row, text="使用已下载的官方模型", fg_color="#64748b", command=self._local_model)
        self.local_button.pack(side="left")
        actions = ctk.CTkFrame(content, fg_color="transparent")
        actions.grid(row=6, column=0, sticky="ew", pady=8)
        self.start_button = ctk.CTkButton(actions, text="开始受力估算", fg_color="#087f8c", command=self.start, state="disabled")
        self.start_button.pack(side="left", padx=(0, 10))
        self.cancel_button = ctk.CTkButton(actions, text="取消", width=80, fg_color="#64748b", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left")
        self.status_label = ctk.CTkLabel(content, text="", anchor="w", wraplength=880, justify="left")
        self.status_label.grid(row=7, column=0, sticky="ew")
        self.progress = ctk.CTkProgressBar(content, progress_color="#087f8c")
        self.progress.grid(row=8, column=0, sticky="ew", pady=6)
        self.progress.set(0)
        result_row = ctk.CTkFrame(content, fg_color="transparent")
        result_row.grid(row=9, column=0, sticky="ew", pady=8)
        self.report_button = ctk.CTkButton(result_row, text="查看受力报告", command=self.open_report, state="disabled")
        self.report_button.pack(side="left", padx=(0, 10))
        self.export_button = ctk.CTkButton(result_row, text="导出 OpenSim 数据包", command=self.export, state="disabled")
        self.export_button.pack(side="left", padx=(0, 10))
        self.folder_button = ctk.CTkButton(result_row, text="打开结果目录", command=self.open_folder, state="disabled")
        self.folder_button.pack(side="left")
        self.log_text = ctk.CTkTextbox(content, height=150)
        self.log_text.grid(row=10, column=0, sticky="ew", pady=(6, 10))
        self.after(150, self._poll)

    def _background(self, function, event="done"):
        def task():
            try:
                self.events.put((event, function()))
            except Exception as exc:
                self.events.put(("cancelled" if isinstance(exc, ForcePoseCancelled) else "error", str(exc)))
        threading.Thread(target=task, daemon=True).start()

    def refresh(self):
        if self.busy:
            return
        workspace = self.app.workspace
        self.trials = {}
        if workspace:
            for trial in list_forcepose_trials(workspace.project_dir):
                label = trial.name if trial != workspace.project_dir else f"{trial.name}（当前项目）"
                self.trials[label] = trial
        self.trial_box.configure(values=list(self.trials) or ["请先导入测试视频"])
        if self.trials:
            label = next((label for label, trial in self.trials.items() if trial == self.trial), next(iter(self.trials)))
            self.trial_box.set(label)
            self._select_trial(label)
        else:
            self.trial = None
            self.result = None
            self.camera_var.set("")
            for child in self.cameras_frame.winfo_children():
                child.destroy()
            self._invalidate()
            self.folder_button.configure(state="disabled")
            self.trial_box.set("请先导入测试视频")
            self.project_label.configure(text="请先选择项目并导入测试视频")
        self._background(check_forcepose_environment, "environment")

    def _select_trial(self, label):
        if self.busy:
            return
        self.trial = self.trials.get(label)
        if self.trial is None:
            return
        self.project_label.configure(text=f"ForcePose · {self.trial.name}")
        for child in self.cameras_frame.winfo_children():
            child.destroy()
        self.images = []
        settings = load_settings(self.trial)
        videos = trial_videos(self.trial)
        self.camera_var.set(settings.get("camera", "") if settings.get("camera") in [path.name for path in videos] else videos[0].name)
        for i, video in enumerate(videos):
            row, col = divmod(i, 4)
            self.cameras_frame.grid_columnconfigure(col, weight=1)
            item = ctk.CTkFrame(self.cameras_frame, corner_radius=4, fg_color="#edf1f3")
            item.grid(row=row, column=col, sticky="nw", padx=(0, 12), pady=4)
            thumbnail = self._thumbnail(video)
            label_widget = ctk.CTkLabel(item, text="视频预览不可用" if thumbnail is None else "", image=thumbnail, width=190, height=108)
            label_widget.pack(padx=5, pady=5)
            label_widget.bind("<Button-1>", lambda _event, name=video.name: self._select_camera(name))
            name = video.stem
            if sum(1 if ord(char) < 128 else 2 for char in name) > 18:
                name = f"{i + 1} · {name[:4]}…{name[-3:]}"
            ctk.CTkRadioButton(item, text=name, variable=self.camera_var, value=video.name,
                               command=self._restore_result).pack(padx=10, pady=(2, 8))
        for entry, key in zip(self.entries, ["mass_kg", "start_seconds", "end_seconds"]):
            entry.delete(0, "end")
            if settings.get(key) is not None:
                entry.insert(0, str(settings[key]))
        self._restore_result()

    def _thumbnail(self, path):
        try:
            import cv2
            capture = cv2.VideoCapture(str(path))
            try:
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok:
                return None
            picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            picture.thumbnail((190, 108))
            background = Image.new("RGB", (190, 108), "#e4e9ec")
            background.paste(picture, ((190 - picture.width) // 2, (108 - picture.height) // 2))
            result = ctk.CTkImage(light_image=background, dark_image=background, size=(190, 108))
            self.images.append(result)
            return result
        except Exception:
            return None

    def _select_camera(self, name):
        if not self.busy:
            self.camera_var.set(name)
            self._restore_result()

    def _settings(self):
        try:
            mass = float(self.mass_entry.get())
            start = float(self.start_entry.get()) if self.start_entry.get().strip() else None
            end = float(self.end_entry.get()) if self.end_entry.get().strip() else None
        except ValueError as exc:
            raise ValueError("请填写实际体重，时间填写数字或留空。") from exc
        result = ForcePoseSettings(self.camera_var.get(), mass, start, end)
        result.validate()
        return result

    def _invalidate(self):
        self.result_check += 1
        self.report_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        if self.result:
            self.status_label.configure(text="设置已编辑，请重新估算后查看对应结果。")

    def _restore_result(self):
        self.result = latest_result(self.trial, self.camera_var.get()) if self.trial else None
        self._invalidate()
        self.folder_button.configure(state="normal" if self.result else "disabled")
        if self.result:
            try:
                settings = self._settings()
            except ValueError:
                self.status_label.configure(text="资料或设置已变化，请重新估算。")
                return
            token, trial, result = self.result_check, self.trial, self.result
            self.status_label.configure(text="正在核对已有结果…")
            self._background(lambda: (token, result_is_current(trial, settings, result)), "result_checked")
        else:
            self.status_label.configure(text="选择机位并填写体重后可开始。")

    def _set_busy(self, value):
        self.busy = value
        for widget in [self.install_button, self.local_button, self.refresh_button, *self.entries]:
            widget.configure(state="disabled" if value else "normal")
        self.trial_box.configure(state="disabled" if value else "readonly")
        self.start_button.configure(state="normal" if not value and self.ready and self.trial else "disabled")
        self.cancel_button.configure(state="normal" if value else "disabled")
        for widget in self.cameras_frame.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ctk.CTkRadioButton):
                    child.configure(state="disabled" if value else "normal")
        if value:
            self._invalidate()

    def start(self):
        if self.busy or getattr(self.app, "analysis_running", False):
            messagebox.showinfo("正在处理", "请等待当前任务完成后再开始受力估算。", parent=self.app)
            return
        try:
            settings = self._settings()
            if self.trial is None:
                raise ValueError("请先选择试次。")
        except ValueError as exc:
            messagebox.showerror("检查资料", str(exc), parent=self.app)
            return
        self.process = ForcePoseProcess()
        trial = self.trial
        self._set_busy(True)
        self.progress.set(0)
        self.log_text.delete("1.0", "end")
        self._background(lambda: run_forcepose(trial, settings, self.process, lambda line: self.events.put(("log", line))))

    def install(self, package=None):
        if self.busy:
            return
        self.process = ForcePoseProcess()
        self._set_busy(True)
        self.status_label.configure(text="正在准备 ForcePose 组件…")
        self._background(lambda: install_forcepose(self.process, lambda line: self.events.put(("log", line)), package), "installed")

    def _local_model(self):
        filename = filedialog.askopenfilename(title="选择已下载的官方模型包", filetypes=[("官方模型包", "*.tar.gz *.bin")])
        if filename:
            self.install(Path(filename))

    def cancel(self):
        if self.process:
            self.status_label.configure(text="正在取消…")
            threading.Thread(target=self.process.cancel, daemon=True).start()

    def _poll(self):
        while not self.events.empty():
            event, value = self.events.get()
            if event == "log":
                self.log_text.insert("end", value + "\n")
                self.log_text.see("end")
                if value.startswith("STAGE "):
                    number = int(value.split()[1])
                    self.progress.set((number - 1) / 4)
                    self.status_label.configure(text=value.split(" ", 2)[2])
                elif value.startswith("FORCEPOSE_PROGRESS "):
                    done, total = map(int, value.split()[1].split("/"))
                    self.progress.set(0.5 + 0.25 * done / total)
            elif event == "environment":
                self.ready = value.ready
                self.env_label.configure(text=value.message)
                self.start_button.configure(state="normal" if self.ready and self.trial and not self.busy else "disabled")
                self.install_button.configure(text="检查/修复 ForcePose 组件" if self.ready else "安装 ForcePose 组件")
            elif event == "installed":
                self._set_busy(False)
                self._background(check_forcepose_environment, "environment")
                self.status_label.configure(text="组件安装完成。")
            elif event == "result_checked":
                token, current = value
                if token != self.result_check or self.busy or self.result is None:
                    continue
                if current:
                    self.status_label.configure(text=f"已有受力结果 · {self.result.sample_count} 个采样点")
                    self.report_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                else:
                    self.status_label.configure(text="资料或设置已变化，请重新估算。")
            elif event == "opened":
                self._set_busy(False)
                try:
                    os.startfile(value)
                except OSError as exc:
                    messagebox.showerror("打开结果", str(exc), parent=self.app)
                self._restore_result()
            elif event == "done":
                self._set_busy(False)
                self.progress.set(1)
                self._restore_result()
            elif event in ("error", "cancelled"):
                self._set_busy(False)
                self.status_label.configure(text=value)
                self.log_text.insert("end", value + "\n")
                if event == "error":
                    self._background(check_forcepose_environment, "environment")
        self.after(150, self._poll)

    def _result_action(self, export=False):
        if self.busy:
            return
        try:
            if self.result is None or self.trial is None:
                raise ValueError("请先完成受力估算。")
            settings = self._settings()
        except Exception as exc:
            messagebox.showerror("检查资料", str(exc), parent=self.app)
            return
        trial, result = self.trial, self.result
        self.process = ForcePoseProcess()
        process = self.process
        self._set_busy(True)
        self.status_label.configure(text="正在核对资料并整理结果…")
        def task():
            if not result_is_current(trial, settings, result):
                raise ValueError("资料或设置已变化，请重新估算。")
            process.check_cancelled()
            target = export_opensim_bundle(trial, result, settings) if export else result.report_path
            process.check_cancelled()
            return target
        self._background(task, "opened")

    def open_report(self):
        self._result_action()

    def export(self):
        self._result_action(export=True)

    def open_folder(self):
        if self.result:
            os.startfile(self.result.output_dir)

    def destroy(self):
        if self.process and self.busy:
            self.process.cancel()
        super().destroy()

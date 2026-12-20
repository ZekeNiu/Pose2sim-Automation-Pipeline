"""List Media Foundation video sources, without activating any capture device."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import subprocess
import sys
from uuid import UUID

from PySide6.QtCore import QObject, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .lab_ui import box, btn, combo, label, note
from .paths import CODE_ROOT, SPORTS3D_PYTHON


@dataclass(frozen=True)
class VideoDevice:
    index: int
    name: str
    identity: str


def _check(hr: int):
    if hr < 0:
        raise OSError(f"Windows Media Foundation 0x{hr & 0xFFFFFFFF:08X}")


def _invoke(obj, slot, *args):
    # IMFAttributes in mfobjects.h. Only Release, GetAllocatedString and SetGUID are used.
    ptr = ct.c_void_p
    table = ct.cast(obj, ct.POINTER(ct.POINTER(ptr))).contents
    function = ct.WINFUNCTYPE(ct.c_long, *([ptr] * (len(args) + 1)))(table[slot])
    return function(obj, *args)


def _guid(text):
    return (ct.c_ubyte * 16).from_buffer_copy(UUID(text).bytes_le)


def _mf_devices() -> list[VideoDevice]:
    """Enumerate exactly as cap_msmf.cpp does, retaining even unnamed device indices."""
    if sys.platform != "win32":
        raise OSError("此系统请手动填写摄像头编号。")
    ptr = ct.c_void_p
    ole = ct.WinDLL("ole32.dll")
    platform = ct.WinDLL("mfplat.dll")
    mf = ct.WinDLL("mf.dll")
    ole.CoTaskMemFree.argtypes = [ptr]
    ole.CoTaskMemFree.restype = None
    ole.CoUninitialize.restype = None
    sources = ct.POINTER(ptr)()
    count = ct.c_uint32()
    attributes = ptr()
    source_type = _guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    video = _guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    friendly = _guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
    symbolic = _guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")

    def string(obj, key):
        result, length = ptr(), ct.c_uint32()
        try:
            if _invoke(obj, 13, key, ct.byref(result), ct.byref(length)) >= 0 and result.value:
                return ct.wstring_at(result, length.value)
            return ""
        finally:
            if result.value:
                ole.CoTaskMemFree(result)

    # A dedicated worker process has no capture thread, UI or existing COM apartment.
    _check(ole.CoInitializeEx(None, 0))
    try:
        _check(platform.MFStartup(0x00020070, 1))  # MFSTARTUP_NOSOCKET
        try:
            _check(platform.MFCreateAttributes(ct.byref(attributes), 1))
            _check(_invoke(attributes, 24, source_type, video))
            _check(mf.MFEnumDeviceSources(attributes, ct.byref(sources), ct.byref(count)))
            devices = []
            for index in range(count.value):
                name = string(sources[index], friendly).strip() or f"摄像头 {index}"
                key = string(sources[index], symbolic) or name
                # Use an opaque identifier to detect changes in Windows device order.
                devices.append(VideoDevice(index, name, hashlib.sha256(key.encode()).hexdigest()))
            return devices
        finally:
            if sources:
                for index in range(count.value):
                    _invoke(sources[index], 2)
                ole.CoTaskMemFree(sources)
            if attributes.value:
                _invoke(attributes, 2)
            platform.MFShutdown()
    finally:
        ole.CoUninitialize()


def list_video_devices() -> list[VideoDevice]:
    """A faulty video driver should neither hang nor crash the main window."""
    result = subprocess.run(
        [str(SPORTS3D_PYTHON), "-B", "-m", "pose2sim_pipeline_gui.lab_devices"],
        cwd=CODE_ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=8,
    )
    if result.returncode:
        raise OSError("无法读取系统设备列表，请重试或手动输入编号。")
    return [VideoDevice(**row) for row in json.loads(result.stdout)]


DEVICE_HELP = """### 本机摄像头

1. 接入 USB 摄像头，点「刷新」。内置摄像头、虚拟摄像头也可能出现在列表中。读取名称时不打开画面。
2. 按标定时的 **机位顺序** 逐个选中并加入。输入框第一行是 cam01，第二行是 cam02。也可直接输入编号，每行一个。
3. 插拔设备后请刷新并核对画面。编号发生变化时，删除对应行并重新添加，重新检查同步。

### 网络摄像头或手机

将相机与这台电脑接入同一个可信局域网，开启相机的 RTSP 服务。把每个设备提供的地址单独粘贴到一行。程序不会扫描局域网。请避免在截图中暴露包含密码的地址。

### 打不开画面

检查 Windows 的「隐私和安全性 → 相机」权限，并关闭可能独占设备的软件。列表只能确认系统已登记该设备。请在预览中核对实际画面、方向和机位。"""


class _Scan(QObject):
    finished = Signal(object, str)

    def run(self):
        try:
            self.finished.emit(list_video_devices(), "")
        except (OSError, ValueError, subprocess.SubprocessError, TypeError):
            self.finished.emit([], "未能读取设备列表，请刷新或手动输入编号。")


class DevicePicker(QWidget):
    """Picker for the ordered source list; do not alter any manually entered URLs."""

    def __init__(self, host, addresses):
        super().__init__()
        from .lab_ui import help_btn

        self.addresses = addresses
        self._selected = {}
        self._devices = {}
        self._scan = None
        self._error = ""
        self.picker = combo([])
        self.picker.setAccessibleName("本机摄像头")
        self.picker.setPlaceholderText("等待检查")
        self.refresh_btn = btn("刷新", self.refresh, "back")
        self.add_btn = btn("添加机位", self.add, "add")
        self.add_btn.setEnabled(False)
        self.warning = note("")
        self.warning.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(
            box(
                label("本机摄像头", "heading"),
                help_btn(self, "连接摄像头", DEVICE_HELP),
                None,
                self.refresh_btn,
            )
        )
        layout.addWidget(box((self.picker, 1), self.add_btn))
        layout.addWidget(self.warning)
        layout.addWidget(label("机位顺序　·　每行一个设备编号或 RTSP 地址", "status"))
        self.picker.currentIndexChanged.connect(self._sync)
        self.addresses.textChanged.connect(self._sync)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        if self._scan is not None:
            return
        self.refresh_btn.setEnabled(False)
        self.picker.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.picker.setPlaceholderText("正在读取摄像头列表…")
        self._scan = _Scan()
        self._scan.finished.connect(self._render)
        QThreadPool.globalInstance().start(self._scan.run)

    @Slot(object, str)
    def _render(self, devices, error):
        self._scan = None
        self._error = error
        self._devices = {d.index: d for d in devices}
        self.picker.blockSignals(True)
        self.picker.clear()
        for d in devices:
            self.picker.addItem(f"{d.index}　{d.name}", d.index)
        self.picker.setPlaceholderText("未读取设备列表" if error else "未发现本机摄像头")
        self.picker.blockSignals(False)
        self.refresh_btn.setEnabled(True)
        self.picker.setEnabled(bool(devices))
        self.select_next()
        self._sync()

    def _lines(self):
        return tuple(t.strip() for t in self.addresses.toPlainText().splitlines() if t.strip())

    def _entered(self):
        return {int(s) for s in self._lines() if s.isascii() and s.isdigit() and len(s) < 9}

    def select_next(self):
        entered = self._entered()
        for i in range(self.picker.count()):
            if self.picker.itemData(i) not in entered:
                self.picker.setCurrentIndex(i)
                return
        self.picker.setCurrentIndex(0 if self.picker.count() else -1)

    def _changed(self):
        return any(
            i not in self._devices or self._devices[i].identity != identity
            for i, identity in self._selected.items()
        )

    def _sync(self):
        entered = self._entered()
        self._selected = {i: key for i, key in self._selected.items() if i in entered}
        index = self.picker.currentData()
        self.add_btn.setEnabled(self._scan is None and index in self._devices and index not in entered)
        self.add_btn.setText("已添加" if index in entered else "添加机位")
        message = self._error
        if self._scan is None and self._changed():
            message = "设备列表发生变化，请删除原机位编号并重新添加。"
        self.warning.setText(message)
        self.warning.setVisible(bool(message))

    def add(self):
        index = self.picker.currentData()
        if index not in self._devices or index in self._entered() or self._scan is not None:
            return
        self._selected[index] = self._devices[index].identity
        self.addresses.setPlainText("\n".join([*self._lines(), str(index)]))
        self.select_next()

    def capture_sources(self):
        if self._selected:
            if self._scan is not None:
                raise ValueError("正在核对摄像头，请稍候。")
            if self._changed():
                raise ValueError("本机设备已变化。请在「连接设备」中核对编号和机位顺序。")
        import cv2

        # VideoCapture(int) interprets the hundreds as the backend id. Lock picked
        # devices to the same MF enumeration; manual entries keep OpenCV's fallback.
        sources = []
        for s in self._lines():
            if s.isascii() and s.isdigit() and len(s) < 9 and int(s) in self._selected:
                if int(s) >= 100:
                    raise ValueError("系统摄像头编号过大，请减少设备数。")
                s = str(cv2.CAP_MSMF + int(s))
            sources.append(s)
        return tuple(sources)


if __name__ == "__main__":
    print(json.dumps([vars(d) for d in _mf_devices()]))

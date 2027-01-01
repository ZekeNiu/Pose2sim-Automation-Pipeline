"""Capability driven camera controls. Requests remain distinct from the reported settings."""

from __future__ import annotations

import subprocess
from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox, QLineEdit

from .lab_ui import btn, combo, box, check, form, note, prompt, edit
from .capture_control import profiles, KEYS
from .lab_devices import list_video_devices

_WHITE = {1: "自动", 2: "白炽灯", 3: "荧光灯", 4: "暖荧光灯", 5: "日光", 6: "阴天", 7: "暮光", 8: "阴影"}


def camera_selector(parent):
    import cv2

    dialog, layout = prompt(parent, "添加相机", 512)
    pick = combo([])
    status = note("正在读取系统设备列表…")
    manual = edit("", "手动输入编号或 RTSP 地址")
    manual.setEchoMode(QLineEdit.PasswordEchoOnEdit)
    manual.setAccessibleName("摄像头编号或 RTSP 地址")
    size = combo(
        [
            ("使用设备默认尺寸", None),
            ("640 × 480", (640, 480)),
            ("1280 × 720", (1280, 720)),
            ("1920 × 1080", (1920, 1080)),
            ("3840 × 2160", (3840, 2160)),
        ]
    )
    rate = combo([("30 帧/秒", 30), ("60 帧/秒", 60), ("25 帧/秒", 25), ("120 帧/秒", 120)])
    layout.addWidget(form(("本机设备", pick), ("手动接入", manual), ("请求尺寸", size), ("请求帧率", rate)))
    layout.addWidget(status)

    def refresh():
        pick.clear()
        try:
            devices = list_video_devices()
        except (OSError, RuntimeError, ValueError, TimeoutError, subprocess.SubprocessError):
            devices = []
        for d in devices:
            pick.addItem(f"{d.index}  ·  {d.name}", d)
        status.setText(
            ("未发现可选设备。" if not devices else "")
            + "手动输入优先。尺寸与帧率用于本机相机，连接后核对实际画面。默认不录音。"
        )

    layout.addWidget(
        box(btn("刷新", refresh), None, btn("取消", dialog.reject), btn("连接", dialog.accept, "cam", True))
    )
    refresh()
    try:
        if not dialog.exec():
            return None
        address = manual.text().strip()
        if address:
            return (
                address,
                ("相机 " + address if address.isdigit() else "网络相机"),
                "",
                rate.currentData(),
                size.currentData(),
            )
        d = pick.currentData()
        if d is None:
            raise ValueError("请选取相机，或填写设备编号或 RTSP 地址。")
        return str(cv2.CAP_MSMF + d.index), d.name, d.identity, rate.currentData(), size.currentData()
    finally:
        manual.clear()
        dialog.deleteLater()


def advanced(parent, status, config):
    cap = status.get("controls", {}).get(str(config["lens"]), {})
    if not cap:
        raise ValueError("尚未收到该镜头的调节范围。请连接配套版本的手机。")
    dialog, layout = prompt(parent, "相机调节", 466)
    fields, controls = [], {}

    def picker(key, title, choices):
        if not choices:
            return
        c = combo(choices)
        c.setCurrentIndex(max(0, c.findData(config.get(key))))
        controls[key] = c
        fields.append((title, c))

    def number(key, title, default, factor=1, decimals=0):
        if not cap.get(key):
            return
        lo, hi = cap[key]
        widget = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            widget.setDecimals(decimals)
            widget.setSingleStep(0.1)
        if key == "exposureNs":
            hi = min(hi, 1_000_000_000 // config["fps"])
        widget.setRange(lo / factor if decimals else lo, hi / factor if decimals else hi)
        widget.setValue(config.get(key, default) / factor if decimals else config.get(key, default))
        controls[key] = widget
        fields.append((title, widget))

    number("zoom", "变焦倍率", 1.0, decimals=2)
    number("ev", f"曝光补偿（档，每档 {cap.get('evStep', 1):.2g} EV）", 0)
    manual = check("手动曝光", "iso" in config)
    if cap.get("iso") and cap.get("exposureNs"):
        fields.append(("", manual))
        number("iso", "感光度 ISO", 200)
        number("exposureNs", "快门时间（毫秒）", 5_000_000, 1_000_000, 4)
    picker("awb", "白平衡", [(_WHITE.get(x, str(x)), x) for x in cap.get("awb", [])])
    white = check("锁定自动白平衡", bool(config.get("lockWhiteBalance")))
    if cap.get("lockWhiteBalance"):
        fields.append(("", white))
    picker("rotation", "方向", [("自动", None)] + [(f"{i}°", i) for i in (0, 90, 180, 270)])
    mirror = check("仅镜像取景", bool(config.get("mirror")))
    fields.append(("", mirror))
    picker("codec", "录像编码", [("H.264" if v == "avc" else "H.265", v) for v in cap.get("codecs", ["avc"])])
    picker(
        "previewCodec",
        "监看编码",
        [("H.264", "avc"), ("JPEG", "jpeg"), ("H.265", "hevc"), ("复用原片编码（录像时）", "source")],
    )

    def update(*_):
        for key in ("iso", "exposureNs", "ev"):
            if key in controls:
                controls[key].setEnabled(manual.isChecked() != (key == "ev"))
        white.setEnabled("awb" in controls and controls["awb"].currentData() == 1)

    manual.toggled.connect(update)
    if "awb" in controls:
        controls["awb"].currentIndexChanged.connect(update)
    update()
    layout.addWidget(form(*fields))
    layout.addWidget(note("手动曝光会关闭自动曝光锁定。变焦和方向改变后需重新核对标定。"))
    layout.addWidget(box(None, btn("取消", dialog.reject), btn("应用", dialog.accept, primary=True)))
    try:
        if not dialog.exec():
            return
        updated = dict(
            config,
            mirror=mirror.isChecked(),
            lockWhiteBalance=bool(cap.get("lockWhiteBalance") and white.isEnabled() and white.isChecked()),
        )
        for key, widget in controls.items():
            updated.pop(key, None)
            value = widget.value() if hasattr(widget, "value") else widget.currentData()
            if widget.isEnabled() and value is not None:
                updated[key] = round(value * 1e6) if key == "exposureNs" else value
        if manual.isChecked():
            updated["lockExposure"] = False
        return updated
    finally:
        dialog.deleteLater()


def match_mode(request, status):
    """For a group change retain the peer's own lens identity and verify all flags."""
    possible = [p for p in profiles(status) if all(p.get(k) == request[k] for k in KEYS[1:])]
    current = (status.get("config") or {}).get("lens")
    for p in sorted(possible, key=lambda c: c["lens"] != current):
        if all(not request.get(k) or p.get(k) for k in ("lockFocus", "lockExposure", "stabilize")):
            return {
                k: request[k]
                for k in ("width", "height", "fps", "lockFocus", "lockExposure", "stabilize", "audio")
                if k in request
            } | {"lens": p["lens"]}
    return None

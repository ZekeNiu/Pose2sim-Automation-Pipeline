"""Self-contained calibration target. The optional local endpoint only serves this document."""
from __future__ import annotations

import base64
import io
import math
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .realtime_calibration_fit import Target


def pattern(target):
    import cv2
    import numpy as np

    cols, rows = target.cols + 1, target.rows + 1
    # Resolve the pattern in whole cells, with half a cell of white quiet zone.
    cell = 2 * (1500 // (max(cols, rows) + 1))
    if target.kind == "chess":
        squares = np.indices((rows, cols)).sum(axis=0) % 2
        grid = np.repeat(np.repeat(squares.astype("uint8") * 255, cell, 0), cell, 1)
    elif target.kind == "charuco":
        ar = cv2.aruco
        dictionary = ar.getPredefinedDictionary(getattr(ar, f"DICT_{target.bits}X{target.bits}_250"))
        grid = ar.CharucoBoard((cols, rows), 1., .75, dictionary).generateImage((cols * cell, rows * cell))
    else:
        raise ValueError("请选择棋盘格或 ChArUco 后再生成电子标定板。")
    image = np.pad(grid, cell // 2, constant_values=255)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("图案生成失败，请减小行列数。")
    return encoded.tobytes()


def board_page(target):
    name = "棋盘格" if target.kind == "chess" else f"ChArUco · {target.bits} 位"
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return (template.replace("@NAME@", name).replace("@COLS@", str(target.cols + 1))
            .replace("@ROWS@", str(target.rows + 1))
            .replace("@IMAGE@", base64.b64encode(pattern(target)).decode("ascii"))).encode("utf-8")


def measured_pitch(target, width, height):
    x, y = float(width) / (target.cols + 1), float(height) / (target.rows + 1)
    if not all(math.isfinite(v) and 0 < v <= 5000 for v in (x, y)):
        raise ValueError("请输入有效的图案宽度和高度。")
    if abs(x - y) > 0.01 * min(x, y):
        raise ValueError("横纵格宽相差超过 1%，请检查显示比例和测量范围，重新测量。")
    return (x + y) / 2


class BoardLink:
    """Bind just the selected LAN interface and a random port, without serving files."""
    def __init__(self, address, document):
        from .capture_link import phone_endpoint
        if not phone_endpoint(address):
            raise ValueError("请选择局域网地址。")
        route = "/" + secrets.token_urlsafe(18)

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(2)
                super().setup()

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != route:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(document)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(document)

        self.server = ThreadingHTTPServer((address, 0), Handler)
        self.url = f"http://{address}:{self.server.server_port}{route}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(.1,), daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def open_board(parent):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QFileDialog
    from .lab_capture import _networks
    from .lab_ui import box, btn, combo, edit, label, note, prompt

    existing = getattr(parent, "board_window", None)
    if existing:
        existing.raise_()
        return

    try:
        target = Target(parent.kind.currentData(), int(parent.cols.text()), int(parent.rows.text()),
                        bits=int(parent.bits.text()) if parent.kind.currentData() == "charuco" else 4)
        doc = board_page(target)
    except (ValueError, RuntimeError) as exc:
        parent._fail(str(exc) if "invalid literal" not in str(exc) else "请核对内角点列数、行数和编码。")
        return

    cols, rows = target.cols + 1, target.rows + 1
    title = "棋盘格" if target.kind == "chess" else f"ChArUco · {target.bits} 位"
    recording = parent.context().get("recording")
    dialog, layout = prompt(parent, f"电子标定板　{title}　{cols} × {rows} 格", 506)
    networks = _networks()
    network = combo(networks)
    network.setAccessibleName("标定板共享网络")
    status = note("平板与电脑连接同一局域网后，扫码打开标定板。也可把离线文件传到平板。")
    image = label("")
    image.setAlignment(Qt.AlignCenter)
    image.hide()
    width, height = edit("", "宽度 mm"), edit("", "高度 mm")
    width.setAccessibleName("实测图案宽度，毫米")
    height.setAccessibleName("实测图案高度，毫米")
    timer = QTimer(dialog)
    timer.setSingleShot(True)
    link = None

    def stop():
        nonlocal link
        if link:
            link.close()
            link = None
            timer.stop()
            network.setEnabled(True)
            image.hide()
            share.setText("显示二维码")
            status.setText("共享已关闭。已打开的标定板可继续使用。")
            dialog.adjustSize()

    def show_code():
        nonlocal link
        if link:
            stop()
            return
        try:
            import segno
            link = BoardLink(network.currentData(), doc)
        except (ImportError, OSError, ValueError) as exc:
            status.setText(f"无法共享，请检查网络或另存离线文件。{exc}")
            return
        qr = segno.make(link.url, micro=False)
        buf = io.BytesIO()
        qr.save(buf, kind="png", scale=4)
        pixmap = QPixmap()
        pixmap.loadFromData(buf.getvalue())
        image.setPixmap(pixmap)
        image.show()
        network.setEnabled(False)
        share.setText("停止共享")
        if not recording:
            parent.measured.setChecked(False)
        status.setText("请用平板扫码。仅共享标定图案，5 分钟后或关闭此窗口时停止共享。")
        timer.start(300000)

    def save():
        path, _ = QFileDialog.getSaveFileName(dialog, "另存电子标定板", f"MotionLab-{cols}x{rows}.html",
                                               "离线网页 (*.html);;标定图案 (*.png)")
        if not path:
            return
        try:
            out = Path(path)
            if out.suffix.lower() not in (".html", ".png"):
                raise ValueError("请使用 .html 或 .png 扩展名")
            with out.open("xb") as stream:
                stream.write(pattern(target) if out.suffix.lower() == ".png" else doc)
        except FileExistsError:
            status.setText("文件已存在，请换一个文件名。")
            return
        except (ValueError, OSError) as exc:
            status.setText(f"未保存标定板。{exc}")
            return
        if not recording:
            parent.measured.setChecked(False)
        status.setText(f"已保存 {out.name}。在平板上打开后再测量。")

    def accept():
        try:
            pitch = measured_pitch(target, width.text(), height.text())
        except ValueError as exc:
            status.setText(str(exc) if "float" not in str(exc) else "请用毫米填写宽度和高度。")
            return
        parent.mm.setText(f"{pitch:.5f}".rstrip("0").rstrip("."))
        parent.measured.setChecked(True)
        dialog.accept()

    share = btn("显示二维码", show_code)
    share.setEnabled(bool(networks))
    timer.timeout.connect(stop)
    layout.addWidget(box((network, 1), share, btn("另存文件", save)))
    layout.addWidget(image)
    layout.addWidget(status)
    close = btn("关闭", dialog.reject)
    # A caller may already be recording. The monitor must stay operable while
    # the operator uses the tablet for common events.
    if recording:
        layout.addWidget(note("在平板上点「同步标记」，固定屏幕位置，轻点切换黑白。"))
        layout.addWidget(box(None, close))
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        parent.board_window = dialog
        parent.finished.connect(dialog.close)
        dialog.finished.connect(lambda *_: stop())
        dialog.finished.connect(lambda *_: setattr(parent, "board_window", None))
        dialog.show()
    else:
        layout.addWidget(note(f"固定屏幕方向和显示大小，量取 {cols} 格的总宽与 {rows} 格的总高，不含白边。"
                              "若调整过画面，请重新测量。没有量具时可先使用相对尺度。"))
        layout.addWidget(box(width, height))
        layout.addWidget(box(None, close, btn("使用实测尺寸", accept, primary=True)))
        try:
            dialog.exec()
        finally:
            stop()
            dialog.deleteLater()

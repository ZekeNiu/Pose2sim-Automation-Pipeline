"""Small in-memory camera views for calibration. The analysis pipeline owns timing and quality gates."""

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


def camera_name(key):
    return f"机位 {int(key[3:])}" if key.startswith("cam") and key[3:].isdigit() else key


def readiness(names, views):
    """Report availability, never infer a successful measurement from a preview."""
    if not names:
        return "请先连接相机。"
    if len(names) == 1:
        return "单机三维估计无需标定。多机重建需再连接相机。"
    recent = [views[k] for k in names if k in views and not views[k].get("stale")]
    if len(recent) < len(names):
        return f"已收到 {len(recent)} / {len(names)} 路画面，请检查连接。"
    trusted = [v for v in recent if v.get("trusted_time")]
    if len(trusted) < 2:
        return "请先核对拍摄时间与共同视场。可先标定，重建还需逐帧对时。"
    if any("manual_offset_s" in v.get("meta", {}) for v in trusted):
        return "已设手动时间偏移。收帧时间不能证明同步曝光。"
    return "已有可比较的时间记录，请核对各路共同视场。"


class CameraPreview(QWidget):
    """Keep at most the latest frame per visible view. Never write or retain a hidden preview."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(102)
        self.views = []
        self.coverage = []
        self.setAccessibleName("各机位取景")

    def show_views(self, names, snapshot, counts=None, selected=None):
        self.views = []
        self.coverage = []
        for key in names:
            view = snapshot.get(key, {})
            image = None if view.get("stale") else view.get("image")
            caption = camera_name(key)
            if counts is not None:
                caption += f"    已采 {len(counts.get(key, []))} 幅"
            self.views.append((caption, image))
            self.coverage.append(((counts or {}).get(key, []), (selected or {}).get(key)))
        self.update()

    def hideEvent(self, event):
        self.views.clear()
        self.coverage.clear()
        super().hideEvent(event)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            if not self.views:
                p.setPen(QColor("#686961"))
                p.drawText(self.rect(), Qt.AlignCenter, "等待画面")
                return
            cols = math.ceil(math.sqrt(len(self.views)))
            rows = math.ceil(len(self.views) / cols)
            w = (self.width() + 8) / cols
            h = (self.height() + 8) / rows
            for i, (caption, frame) in enumerate(self.views):
                x, y = i % cols * w, i // cols * h
                area = QRectF(x, y, w - 8, h - 8)
                p.save()
                path = QPainterPath()
                path.addRoundedRect(area, 8, 8)
                p.setClipPath(path)
                p.fillPath(path, QColor("#efefeb"))
                if frame is not None and frame.size:
                    bgr = np.ascontiguousarray(frame)
                    image = QImage(bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888)
                    scale = min(area.width() / image.width(), area.height() / image.height())
                    dest = QRectF(0, 0, scale * image.width(), scale * image.height())
                    dest.moveCenter(area.center())
                    p.drawImage(dest, image)
                    previous, selected = self.coverage[i]
                    for board in previous:
                        u, v = board.uv.mean(axis=0)
                        point = QPointF(dest.left() + (u + .5) * scale, dest.top() + (v + .5) * scale)
                        p.setPen(QPen(QColor("#ffffff"), 1.5))
                        active = board is selected
                        p.setBrush(QColor("#df6412" if active else "#168078"))
                        radius = 5 if active else 3
                        p.drawEllipse(point, radius, radius)
                else:
                    p.setPen(QColor("#65665f"))
                    p.drawText(area, Qt.AlignCenter, "等待画面")
                title = QRectF(x + 7, y + 7, p.fontMetrics().horizontalAdvance(caption) + 18, 26)
                p.setBrush(QColor("#d8ffffff"))
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(title, 6, 6)
                p.setPen(QColor("#232421"))
                p.drawText(title, Qt.AlignCenter, caption)
                p.restore()

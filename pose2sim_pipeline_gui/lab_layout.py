"""MotionLab's camera planning page. This is an editable sketch, not a calibration."""

from __future__ import annotations

from copy import deepcopy
from math import hypot, tan, radians

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QScrollBar, QVBoxLayout, QWidget

from .camera_layout import (
    REFERENCE_METRES,
    SCOPES,
    angles,
    arrange,
    auto_named,
    coordinates,
    placement,
    unique_name,
)
from .lab_ui import box, btn, edit, form, help_btn, label, line, prompt, tabs


HELP = """**布置相机**

正前方按被拍者开始时的朝向确定。沿直线移动时，向上的箭头表示行进方向。
拖动相机改变方位和远近，单击相机或名称可精确填写。按空格键轮换机位，再用方向键微调，按回车编辑。

原地活动可以从距中心约 3 米处试拍。离得太近容易出画，太远则难以看清关节。
直线移动要检查起点和终点，区域活动要走到边缘、转身，确认全程至少有两个视角能看清需要分析的部位。

**怎样看图**

浅灰色表示假设的水平视野，交叠处较深。扇面以 50° 示意，未计入真实镜头、遮挡和画面裁切。
图中角度和距离仅用于摆放。实际位置和朝向由相机校准确定。

已有录像按拍摄时的方位登记，数量或位置不详时可以留空。只有方向时，图标暂放在圆环上。
相机数量不详时，无法判断录像是否收齐。

**建议依据**

OpenCap 研究（Uhlrich 等，2023，DOI 10.1371/journal.pcbi.1011462）建议双机原地活动约为左右 45°，步行约为左右 30°。
三机和五机参考该研究的实验布局。四机和更多视角采用可调整的示例，选择时应优先考虑实际活动范围和遮挡。
"""


def _point(angle, radius):
    return QPointF(*coordinates(angle, radius))


def _pen(colour, width=1, style=Qt.SolidLine):
    return QPen(QColor(colour), width, style, Qt.RoundCap, Qt.RoundJoin)


class _Canvas(QWidget):
    """A common metre-to-pixel transform for the whole plan. Labels stay screen-sized."""

    edited = Signal()
    edit_requested = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 242)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("机位俯视图")
        self.cameras = []
        self.scope = "static"
        self.capture = True
        self.active = -1
        self.drag = None
        self.regions = {}
        self.unplaced = QScrollBar(Qt.Vertical, self)
        self.unplaced.setAccessibleName("未定位机位")
        self.unplaced.valueChanged.connect(self.update)
        self.unplaced.hide()

    def load(self, data):
        self.capture = data["mode"] == "capture"
        self.scope = data["scope"]
        self.cameras = data["cameras"]
        self.active = -1
        self.drag = None
        self.regions.clear()
        self.unplaced.setValue(0)
        self._fit_unplaced()
        self.update()

    def _fit_unplaced(self):
        unknown = [i for i, c in enumerate(self.cameras) if c["angle"] is None]
        visible = max(1, (self.height() - 51) // 38 + 1)
        self.unplaced.setGeometry(121, 6, 10, self.height() - 12)
        self.unplaced.setPageStep(visible)
        self.unplaced.setRange(0, max(0, len(unknown) - visible))
        self.unplaced.setVisible(len(unknown) > visible)
        if self.active in unknown:
            row = unknown.index(self.active)
            self.unplaced.setValue(max(row - visible + 1, min(row, self.unplaced.value())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_unplaced()

    def wheelEvent(self, event):
        if self.unplaced.isVisible() and event.position().x() < 134:
            delta = event.angleDelta().y()
            if delta:
                self.unplaced.setValue(self.unplaced.value() + (1 if delta < 0 else -1))
                event.accept()
                return
        super().wheelEvent(event)

    def _transform(self):
        # Keep the scale fixed throughout a drag. Refit only on release.
        if self.drag is not None:
            return self.drag[:2]
        margin = 128 if any(c["angle"] is None for c in self.cameras) else 0
        origin = QPointF((self.width() + margin) / 2, self.height() / 2)
        extent = max([REFERENCE_METRES] + [c["distance"] or 0 for c in self.cameras])
        radius = min(self.height() * 0.39, (self.width() - margin) * 0.33)
        return origin, radius / extent

    def _positions(self, center, scale):
        # Unknown angles remain off the diagram until the operator places them.
        row = -self.unplaced.value()
        for i, cam in enumerate(self.cameras):
            if cam["angle"] is None:
                y = 30 + row * 38
                if 0 < y < self.height() - 20:
                    yield i, QPointF(22, y)
                row += 1
            else:
                yield i, center + _point(cam["angle"], (cam["distance"] or REFERENCE_METRES) * scale)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        center, scale = self._transform()
        ring = REFERENCE_METRES * scale
        positions = dict(self._positions(center, scale))
        placed = {i: pt for i, pt in positions.items() if self.cameras[i]["angle"] is not None}
        if not self.cameras:
            p.setPen(QColor("#666660"))
            p.drawText(self.rect(), Qt.AlignCenter, "相机数量未知，点「＋」添加机位")
            return

        # Each view is a single wedge projected from the lens toward the centre.
        # The circular clip is a drafting boundary, not a camera range limit.
        extent = max([ring] + [hypot(pt.x() - center.x(), pt.y() - center.y()) for pt in placed.values()])
        clip = QPainterPath()
        clip.addEllipse(center, extent, extent)
        p.save()
        p.setClipPath(clip)
        for i, pt in placed.items():
            if self.cameras[i]["distance"] is None or (len(placed) > 16 and i != self.active):
                continue
            angle = self.cameras[i]["angle"]
            alpha = 29 if i == self.active else min(19, 56 // len(placed))
            self._fan(p, pt, angle, extent, alpha)
            if self.capture and self.drag and self.drag[-1] and i == self.active:
                suggested = angles(len(self.cameras), self.scope)[i]
                self._fan(p, center + _point(suggested, ring), suggested, extent)
        p.restore()

        p.setPen(_pen("#ccccc8"))
        p.drawEllipse(center, ring, ring)
        for a in range(0, 360, 30):
            p.drawLine(center + _point(a, ring - 4), center + _point(a, ring + 4))
        self._target(p, center, max(ring, 91))
        if self.capture and self.active in placed:
            i = self.active
            reference = center + _point(angles(len(self.cameras), self.scope)[i], ring)
            delta = positions[i] - reference
            if hypot(delta.x(), delta.y()) > 40:
                p.setPen(_pen("#868681", 1.2, Qt.DashLine))
                p.drawEllipse(reference, 14, 14)
                offset = delta * (14 / hypot(delta.x(), delta.y()))
                p.drawLine(reference + offset, positions[i])

        self.regions = {}
        occupied = [QRectF(pt.x() - 18, pt.y() - 18, 36, 36) for pt in positions.values()]
        axis = max(ring, 91) * 0.65
        occupied.append(QRectF(center.x() - 35, center.y() - axis - 24, 70, axis + 54))
        # Reserve label space for the active camera first. Paint its icon last.
        for i in sorted(positions, key=lambda j: j != self.active):
            pt = positions[i]
            hot = QRectF(pt.x() - 19, pt.y() - 19, 38, 38)
            caption = QRectF()
            if i == self.active or len(placed) <= 8 or i not in placed:
                caption = self._caption(p, i, pt, center, occupied)
                occupied.append(caption)
            self.regions[i] = (hot, caption)
        for i in reversed(self.regions):
            self._camera(p, positions[i], self.cameras[i]["angle"], i == self.active)

    @staticmethod
    def _fan(p, origin, angle, extent, alpha=None):
        p.save()
        p.translate(origin)
        p.rotate(angle)
        half = 2 * extent * tan(radians(25))
        left, right = QPointF(-half, 2 * extent), QPointF(half, 2 * extent)
        if alpha is None:
            p.setPen(_pen("#b2b2ac", 1, Qt.DashLine))
            p.drawPolyline([left, QPointF(), right])
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(37, 39, 47, alpha))
            p.drawPolygon(QPolygonF([QPointF(), left, right]))
        p.restore()

    def _target(self, p, center, ring):
        p.save()
        p.translate(center)
        if self.scope == "line":
            width, height = 52, ring * 1.3
        elif self.scope == "area":
            width, height = ring * 1.25, ring * 0.86
        else:
            width = height = max(58, ring * 0.36)
        zone = QRectF(-width / 2, -height / 2, width, height)
        p.setPen(_pen("#494944", 1.25, Qt.DashLine))
        p.drawRoundedRect(zone, 7, 7)
        p.setPen(_pen("#252522", 1.5))
        arrow = -max(42, ring * 0.65)
        if self.scope == "line":
            p.drawLine(QPointF(0, height / 2 - 7), QPointF(0, arrow))
            direction = "行进方向"
        else:
            p.drawText(zone, Qt.AlignCenter, "采集区")
            p.drawLine(QPointF(0, -height / 2), QPointF(0, arrow))
            direction = "正前方"
        p.drawPolyline([QPointF(-4, arrow + 6), QPointF(0, arrow), QPointF(4, arrow + 6)])
        if direction == "行进方向" or not any(
            cam["angle"] == 0 and cam["name"] == direction for cam in self.cameras
        ):
            p.drawText(QRectF(-48, arrow - 26, 96, 22), Qt.AlignCenter, direction)
        p.restore()

    def _caption(self, p, index, pt, center, occupied):
        cam = self.cameras[index]
        known = cam["angle"] is not None
        active = index == self.active
        p.save()
        font = self.font()
        font.setPixelSize(15 if known else 14)
        font.setWeight(font.Weight.DemiBold if known else font.Weight.Normal)
        p.setFont(font)
        fm = QFontMetrics(font)
        name = fm.elidedText(cam["name"], Qt.ElideMiddle, 172 if known else 70)
        if active and known:
            detail = f"距中心约 {cam['distance']:g} 米" if cam["distance"] else "距离未知"
            if not auto_named(index, cam):
                detail = f"{cam['angle']:g}° · {detail}"
        elif known and cam["distance"] is None:
            detail = "距离未知"
        else:
            detail = ""
        w = max(fm.horizontalAdvance(name), fm.horizontalAdvance(detail)) + 10
        h = fm.height() * (2 if detail else 1) + 4
        outward = 1 if pt.x() >= center.x() or not known else -1
        x = pt.x() + 20 if outward == 1 else pt.x() - 20 - w
        y = pt.y() - h / 2
        above = pt.y() < center.y()
        away = pt.y() - 21 - h if above else pt.y() + 21
        candidates = [(x, y), (x, away), (pt.x() - w / 2, away), (x, y + h), (x, y - h)]
        for left, top in candidates:
            rect = QRectF(max(0, min(left, self.width() - w)), max(0, min(top, self.height() - h)), w, h)
            if not any(r.intersects(rect) for r in occupied):
                break
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 230 if active else 175))
        p.drawRoundedRect(rect, 4, 4)
        p.setPen(QColor("#22221f"))
        p.drawText(rect, Qt.AlignCenter, name + ("\n" + detail if detail else ""))
        p.restore()
        return rect

    @staticmethod
    def _camera(p, pt, angle, active):
        p.save()
        p.translate(pt)
        if active:
            p.setPen(_pen("#666660", 1.3))
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(QPointF(), 18, 18)
        p.rotate(angle if angle is not None else -90)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#252522" if angle is not None else "#888882"))
        p.drawRoundedRect(QRectF(-11, -10, 22, 15), 3, 3)
        p.drawPolygon(QPolygonF([QPointF(-3, 6), QPointF(3, 6), QPointF(7, 12), QPointF(-7, 12)]))
        p.restore()

    def _hit(self, pt):
        return next((i for i, regions in self.regions.items() if any(r.contains(pt) for r in regions)), -1)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.active = self._hit(event.position())
        if self.active >= 0:
            self.drag = (*self._transform(), event.position(), self.cameras[self.active], False)
        self.update()

    def mouseMoveEvent(self, event):
        if not self.drag:
            target = self._hit(event.position())
            self.setCursor(Qt.OpenHandCursor if target >= 0 else Qt.ArrowCursor)
            self.setToolTip(self.cameras[target]["name"] + " · 拖动调整，单击编辑" if target >= 0 else "")
            return
        center, scale, start, original, moved = self.drag
        delta = event.position() - start
        if not moved and delta.manhattanLength() < 4:
            return
        self.drag = center, scale, start, original, True
        self.setCursor(Qt.ClosedHandCursor)
        if original["angle"] is None:
            offset = event.position() - center
        else:
            offset = _point(original["angle"], scale * (original["distance"] or REFERENCE_METRES)) + delta
        self._move(original, *placement(offset.x() / scale, offset.y() / scale))

    def _move(self, original, angle, distance):
        i = self.active
        name = unique_name(self.cameras, i, angle) if auto_named(i, original) else original["name"]
        self.cameras[i] = dict(name=name, angle=angle, distance=distance)
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag and event.button() == Qt.LeftButton:
            moved = self.drag[-1]
            self.drag = None
            self.unsetCursor()
            self.update()
            if moved:
                self._fit_unplaced()
                self.edited.emit()
            else:
                self.edit_requested.emit(self.active)

    def keyPressEvent(self, event):
        key = event.key()
        if self.drag and key == Qt.Key_Escape:
            self.cameras[self.active] = self.drag[3]
            self.drag = None
            self.unsetCursor()
        elif self.drag or not self.cameras:
            return super().keyPressEvent(event)
        elif key == Qt.Key_Space:
            self.active = (self.active + 1) % len(self.cameras)
            self._fit_unplaced()
        elif self.active >= 0 and key in (Qt.Key_Enter, Qt.Key_Return):
            self.edit_requested.emit(self.active)
        elif self.active >= 0 and key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            camera = self.cameras[self.active]
            angle = (camera["angle"] or 0) + int(key == Qt.Key_Right) - int(key == Qt.Key_Left)
            distance = (camera["distance"] or REFERENCE_METRES) + 0.1 * (
                int(key == Qt.Key_Up) - int(key == Qt.Key_Down)
            )
            if key in (Qt.Key_Left, Qt.Key_Right):
                self._move(camera, (angle + 180) % 360 - 180, camera["distance"])
            else:
                self._move(camera, camera["angle"], max(0.1, round(distance, 1)))
            self._fit_unplaced()
            self.edited.emit()
        else:
            return super().keyPressEvent(event)
        self.update()


class LayoutPage(QWidget):
    """One camera plan for the open project. Stored mode is a legacy layout hint only."""

    changed = Signal()
    proceed = Signal()

    def __init__(self):
        super().__init__()
        self.minus = btn("−", lambda: self._resize(-1), kind="flat")
        self.plus = btn("＋", lambda: self._resize(1), kind="flat")
        self.count = label("")
        self.count.setAlignment(Qt.AlignCenter)
        self.count.setMinimumWidth(32)
        for control, name in ((self.minus, "减少相机"), (self.plus, "增加相机")):
            control.setAccessibleName(name)
            control.setFixedWidth(38)
        stepper = box(self.minus, self.count, self.plus, gap=0, name="tabs")
        scopes, self.scopes = tabs(["原地", "沿直线移动", "区域内移动"], self._scope)
        self.range_controls = box(label("运动范围"), scopes)
        self.hint = label("", wrap=True)
        self.reset = btn("恢复建议位置", self._reset, "back", kind="flat")
        self.canvas = _Canvas()
        self.canvas.edited.connect(self._changed)
        self.canvas.edit_requested.connect(self._edit)
        self.continue_button = btn("下一步", self.proceed.emit, "next", primary=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(
            box(
                label("相机数量"),
                stepper,
                12,
                self.range_controls,
                None,
                self.reset,
                help_btn(self, "怎样布置相机", HELP),
            )
        )
        layout.addWidget(line())
        layout.addWidget(self.canvas, 1)
        layout.addWidget(line())
        layout.addWidget(box((self.hint, 1), self.continue_button))
        self.set_layout(None)

    def set_layout(self, data, plan=()):
        default = dict(mode="capture", scope="static", cameras=arrange(2, "static"))
        imported = dict(
            mode="import", scope="static", cameras=[dict(name=name, angle=None, distance=None) for name in plan]
        )
        self._data = deepcopy(data) if data is not None else (imported if plan else default)
        for cam in self._data["cameras"]:
            cam.setdefault("angle", None)
            cam.setdefault("distance", None)
        self._refresh()

    def value(self):
        return deepcopy(self._data)

    def _refresh(self):
        self.canvas.load(self._data)
        capture = self.canvas.capture
        self.scopes[SCOPES.index(self.canvas.scope)].setChecked(True)
        n = len(self.canvas.cameras)
        self.range_controls.setEnabled(n > 0)
        self.count.setText(str(n) if n else "未知")
        self.minus.setEnabled(n > int(capture))
        self.plus.setEnabled(n < 99)
        self._feedback()

    def _suggested(self):
        if not self.canvas.capture:
            return False
        cameras = self.canvas.cameras
        return all(
            cam["angle"] == a and cam["distance"] == REFERENCE_METRES
            for cam, a in zip(cameras, angles(len(cameras), self.canvas.scope))
        )

    def _feedback(self):
        suggested = self._suggested()
        self.reset.setVisible(self.canvas.capture and not suggested)
        cams = self.canvas.cameras
        if not cams:
            text = "未设置预期机位，无法判断录像是否收齐。"
        elif any(c["angle"] is None for c in cams):
            text = "按实际方位拖动左侧相机，位置不详可留空。"
        elif len(cams) == 1:
            text = "三维重建至少需要两个机位。"
        elif suggested:
            text = "建议距中心约 3 米。拖动相机调整位置，单击精确填写。"
        else:
            text = "拖动相机调整位置，单击相机或名称可精确填写。"
        self.hint.setText(text)

    def _changed(self):
        self._feedback()
        self.changed.emit()

    def _scope(self, index):
        if self.canvas.scope != SCOPES[index]:
            suggested = self._suggested()
            self._data["scope"] = SCOPES[index]
            self._arrange(len(self.canvas.cameras), suggested)

    def _resize(self, delta):
        self._arrange(len(self.canvas.cameras) + delta, self._suggested())

    def _reset(self):
        self._arrange(len(self.canvas.cameras), True)

    def _arrange(self, n, reset):
        self._data["cameras"] = arrange(
            n, self._data["scope"], self.canvas.cameras, capture=self.canvas.capture, reset=reset
        )
        self._refresh()
        self.changed.emit()

    def _edit(self, index):
        cameras = self.canvas.cameras
        cam = cameras[index]
        dialog, layout = prompt(self, "机位设置")
        name = edit("" if auto_named(index, cam) else cam["name"])
        angle = QDoubleSpinBox()
        angle.setDecimals(0)
        angle.setRange(-181, 180)
        angle.setSuffix("°")
        distance = QDoubleSpinBox()
        distance.setDecimals(1)
        distance.setRange(0, 999)
        distance.setSingleStep(0.1)
        distance.setSuffix(" 米")
        for field in (angle, distance):
            field.setSpecialValueText("未知")
            field.setButtonSymbols(QDoubleSpinBox.NoButtons)
        angle.setValue(cam["angle"] if cam["angle"] is not None else angle.minimum())
        distance.setValue(cam["distance"] or distance.minimum())
        hint = label("正前方为 0°，向左为负，向右为正。", "muted")
        save = btn("确定", dialog.accept, primary=True)

        def validate():
            value = angle.value() if angle.value() >= -180 else None
            name.setPlaceholderText(unique_name(cameras, index, value))
            duplicate = any(
                i != index and item["name"].casefold() == name.text().strip().casefold()
                for i, item in enumerate(cameras)
            )
            save.setEnabled(not duplicate)
            hint.setText("已有同名机位，请换个名称。" if duplicate else "正前方为 0°，向左为负，向右为正。")

        name.textChanged.connect(validate)
        angle.valueChanged.connect(validate)
        validate()
        unknown = btn(
            "位置未知",
            lambda: (angle.setValue(angle.minimum()), distance.setValue(distance.minimum())),
            kind="flat",
        )
        controls = box(unknown, None, btn("取消", dialog.reject), save)
        layout.addWidget(form(("名称", name), ("方位角", angle), ("距中心", distance)))
        layout.addWidget(hint)
        layout.addWidget(controls)
        save.setDefault(True)
        if dialog.exec() == QDialog.Accepted:
            cameras[index] = dict(
                name=name.text().strip() or name.placeholderText(),
                angle=angle.value() if angle.value() >= -180 else None,
                distance=distance.value() or None,
            )
            self.canvas.active = index
            self.canvas._fit_unplaced()
            self.canvas.update()
            if cam != cameras[index]:
                self._changed()
        dialog.deleteLater()

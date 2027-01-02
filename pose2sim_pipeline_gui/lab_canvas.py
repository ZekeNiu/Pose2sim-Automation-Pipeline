"""Interactive projections, VTP mesh view, preview thumbnails and time-domain plots."""

from __future__ import annotations

import ctypes as ct
import math
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from itertools import pairwise

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QSurfaceFormat,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QSizePolicy, QWidget

from .lab_muscle_colors import NATURAL_RGB
from .lab_osim import world_normals

LINKS = [("Head", "Neck"), ("Neck", "Hip"), ("RShoulder", "LShoulder"), ("LHip", "RHip")]
for side in "RL":
    for chain in [
        ("Neck", "Shoulder", "Elbow", "Wrist"),
        ("Hip", "Knee", "Ankle", "Heel", "BigToe", "SmallToe", "Ankle"),
        ("Shoulder", "Hip"),
    ]:
        pts = [side + k if k != "Neck" else k for k in chain]
        LINKS.extend(pairwise(pts))
SELECTABLE = {
    side + key: prefix + "_" + key.lower()
    for side, prefix in (("R", "right"), ("L", "left"))
    for key in ("Shoulder", "Hip", "Knee", "Elbow", "Wrist", "Ankle", "BigToe", "Heel", "Forearm")
}
SELECTABLE.update(Hip="pelvis", Neck="neck", Lumbar="lumbar", Head="head")


def pen(color, width):
    return QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


class CameraView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(100, 80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QImage()
        self.name = ""
        self.points = {}

    def show_frame(self, name, bgr, points=None):
        self.name = name
        self.points = points or {}
        if bgr is not None:
            bgr = np.ascontiguousarray(bgr)
            self.image = QImage(
                bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888
            ).copy()
        else:
            self.image = QImage()
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), 9, 9)
            p.fillPath(path, QColor("#f1f1ee"))
            p.setClipPath(path)
            if self.image.isNull():
                p.setPen(QColor("#787870"))
                p.drawText(self.rect(), Qt.AlignCenter, self.name or "等待画面")
                return
            w, h = self.image.width(), self.image.height()
            k = min(self.width() / w, self.height() / h)
            x, y = (self.width() - w * k) / 2, (self.height() - h * k) / 2
            p.drawImage(QRectF(x, y, w * k, h * k), self.image)
            pts = {n: QPointF(x + k * v[0], y + k * v[1]) for n, v in self.points.items()}
            for color, size in (("#99000000", 3.4), ("#ffffec", 1.5)):
                p.setPen(pen(color, size))
                for a, b in LINKS:
                    if a in pts and b in pts:
                        p.drawLine(pts[a], pts[b])
            p.setBrush(QColor("#fff"))
            p.setPen(pen("#332d24", 1))
            for pt in pts.values():
                p.drawEllipse(pt, 2.5, 2.5)
            if self.name:
                rect = QRectF(9, 9, p.fontMetrics().horizontalAdvance(self.name) + 20, 25)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#bc20201d"))
                p.drawRoundedRect(rect, 6, 6)
                p.setPen(Qt.white)
                p.drawText(rect, Qt.AlignCenter, self.name)


class Orbit:
    def start_view(self):
        self.setMinimumSize(160, 92)
        self.press = None
        self.setCursor(Qt.OpenHandCursor)
        self.reset_view()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = 0.75, -0.13, 1.0
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.press = event.position()
        self.setCursor(Qt.ClosedHandCursor)
        self.last = self.press

    def mouseMoveEvent(self, event):
        if self.press is not None:
            dx = event.position() - self.last
            self.last = event.position()
            self.yaw += dx.x() * 0.012
            self.pitch = max(-1.4, min(1.4, self.pitch - dx.y() * 0.009))
            self.update()

    def mouseReleaseEvent(self, event):
        if self.press is not None and (self.press - event.position()).manhattanLength() < 5:
            hits = getattr(self, "hits", {})
            if hits:
                nearest = min(hits, key=lambda name: (hits[name] - event.position()).manhattanLength())
                if (hits[nearest] - event.position()).manhattanLength() < 20:
                    self.picked.emit(SELECTABLE[nearest])
        self.press = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def wheelEvent(self, event):
        self.zoom = max(0.4, min(4, self.zoom * math.exp(event.angleDelta().y() / 1200)))
        self.update()

    def rotation(self):
        a, b, c, d = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        return np.array([[a, 0, b], [-b * d, c, a * d], [-b * c, -d, a * c]], np.float32)


class StickView(Orbit, QWidget):
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.start_view()
        self.points, self.hits = {}, {}
        self.joints = {"right_knee"}
        self.message = "开始预览后显示三维骨架"
        self.center = None

    def paintEvent(self, event):
        self.hits = {}
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()
            if not self.points:
                p.setPen(QColor("#82827c"))
                p.drawText(
                    self.rect().adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap, self.message
                )
                return
            data = {k: np.array(v, dtype=float) for k, v in self.points.items() if np.isfinite(v).all()}
            for key, a, b in (("Hip", "LHip", "RHip"), ("Neck", "LShoulder", "RShoulder")):
                if key not in data and a in data and b in data:
                    data[key] = (data[a] + data[b]) / 2
            if "Head" not in data and "Nose" in data:
                data["Head"] = data["Nose"]
            if not data:
                return
            if self.center is None:
                arr = np.array(list(data.values()))
                self.center = (arr.min(0) + arr.max(0)) / 2
                self.height_m = max(1.65, np.ptp(arr[:, 1]) * 1.1)
            center = self.center.copy()
            if "Hip" in data and getattr(self, "follow_hip", True):
                center[[0, 2]] = data["Hip"][[0, 2]]
            rot = self.rotation()
            scale = min(h / self.height_m, w / 1.65) * 0.88 * self.zoom

            def project(v):
                a, b, _ = rot @ (v - center)
                return QPointF(w / 2 + a * scale, h / 2 - b * scale) + getattr(self, "pan", QPointF())

            p.setPen(pen("#e7e7e1", 1))
            for i in np.arange(-1, 1.01, 0.25) if getattr(self, "show_ground", True) else ():
                for a, b in (([i, 0, -1], [i, 0, 1]), ([-1, 0, i], [1, 0, i])):
                    p.drawLine(
                        project(center * np.array([1, 0, 1]) + a), project(center * np.array([1, 0, 1]) + b)
                    )
            if getattr(self, "axes", False):
                origin = QPointF(51, h-48)
                for j, color in enumerate(("#983f32", "#20654a", "#365f91")):
                    dx, dy, _ = rot[:, j]
                    end = origin+QPointF(float(dx)*29, -float(dy)*29)
                    p.setPen(pen(color, 1.5))
                    p.drawLine(origin, end)
                    p.drawText(end+QPointF(3, 2), "XYZ"[j])
            pts = {k: project(v) for k, v in data.items()}
            for a, b in LINKS:
                if a not in pts or b not in pts:
                    continue
                p.setPen(pen("#9b9c94" if b.startswith("L") else "#32332f", max(2.0, scale * 0.022)))
                p.drawLine(pts[a], pts[b])
            for k, pt in pts.items():
                if k not in {x for e in LINKS for x in e}:
                    continue
                active = SELECTABLE.get(k) in self.joints
                if k in SELECTABLE:
                    self.hits[k] = pt
                if active:
                    p.setBrush(QColor("#efe6d2"))
                    p.setPen(pen("#ae8c53", 1.2))
                    p.drawEllipse(pt, 13, 13)
                p.setPen(pen("#22231f", 1.7))
                p.setBrush(QColor("#242421" if active else "white"))
                r = 5.3 if k in SELECTABLE else 3.4
                p.drawEllipse(pt, r, r)


_BONE_VERTEX = """#version 120
varying vec3 viewNormal;
varying vec3 pigment;
varying vec4 surface;
void main() {
    gl_Position = gl_ProjectionMatrix * (gl_ModelViewMatrix * gl_Vertex);
    viewNormal = mat3(gl_ModelViewMatrix) * gl_Normal;
    pigment = gl_Color.rgb;
    surface = gl_MultiTexCoord0;
}
"""

_BONE_FRAGMENT = """#version 120
varying vec3 viewNormal;
varying vec3 pigment;
varying vec4 surface;
uniform vec2 tissue;
float strand(float phase) {
    return sin(phase) * (1.0 - smoothstep(1.0, 3.1, fwidth(phase)));
}
void main() {
    vec3 n = viewNormal * inversesqrt(max(dot(viewNormal, viewNormal), 1.0e-10));
    if (!gl_FrontFacing) n = -n;
    float key = max(0.0, dot(n, normalize(vec3(-0.42, 0.61, 0.69))));
    float fill = max(0.0, dot(n, normalize(vec3(0.72, -0.12, 0.66))));
    float highlight = pow(max(0.0, dot(n, normalize(vec3(-0.42, 0.61, 1.69)))), 20.0);
    // Approximate display encoding after diffuse lighting. Do not darken
    // the silhouette a second time as the surface turns away from the key.
    float diffuse = sqrt(0.17 + 0.55 * key + 0.18 * fill + 0.04 * max(n.z, 0.0));
    vec3 base = pigment;
    float gloss = 0.065;
    if (tissue.x > 0.5) {
        vec3 p = surface.xyz;
        float bend = 0.63 * sin(.07*p.z + .19*p.y) + .29 * sin(.12*p.z - .24*p.x);
        float u = 1.44*p.x + 1.31*p.y + bend;
        float v = -2.17*p.x + 2.88*p.y + 1.7*bend;
        // Vary strand spacing in the reference surface. A regular wave
        // forms conspicuous concentric rings on wide, flattened muscles.
        float grain = .031 * strand(u + 1.32*sin(.23*v) + .68*sin(.31*u))
                    + .037 * strand(v + .92*sin(.55*u))
                    + .016 * strand(.48*p.x - .54*p.y + .36*bend);
        float ivory = smoothstep(0.04, 1.0, surface.w);
        if (tissue.x < 1.5) base = mix(base, vec3(.96, .92, .84), ivory);
        base *= 1.0 + grain * (1.0 - .54 * ivory);
        gloss = .096 + .045 * ivory + .1 * tissue.y;
    }
    gl_FragColor = vec4(diffuse * base + gloss * highlight, 1.0);
}
"""


def _bone_shader():
    """Use the compatibility context when available. Older drivers retain vertex lighting."""
    try:
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        program = QOpenGLShaderProgram()
        if (
            program.addShaderFromSourceCode(QOpenGLShader.Vertex, _BONE_VERTEX)
            and program.addShaderFromSourceCode(QOpenGLShader.Fragment, _BONE_FRAGMENT)
            and program.link()
        ):
            return program
    except (ImportError, RuntimeError):
        return None
    return None


def _view_matrices(poses, rotation, center):
    """Compose each rigid frame with the orbit once, in OpenGL column-major order."""
    result = np.zeros((len(poses), 4, 4), dtype=np.float32)
    result[:, :3, :3] = rotation @ poses[:, :, :3]
    result[:, :3, 3] = (poses[:, :, 3] - center) @ rotation.T
    result[:, 3, 3] = 1
    return np.ascontiguousarray(result.transpose(0, 2, 1))


def _surface_depth(vertices, rotation, center, offset, *, pick=False):
    """Frontmost triangle under an orthographic cursor. Used only on a zoomed drag start."""
    view = vertices.reshape(-1, 3) @ rotation.T
    view -= rotation @ center + offset
    a, b, c = view.reshape(-1, 3, 3).transpose(1, 0, 2)

    def area(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    weights = np.stack([area(b, c), area(c, a), area(a, b)], axis=1)
    total = weights.sum(axis=1)
    inside = (np.all(weights >= 0, axis=1) | np.all(weights <= 0, axis=1)) & (np.abs(total) > 1e-12)
    if not inside.any():
        return None
    depths = view[:, 2].reshape(-1, 3)[inside]
    z = np.sum(weights[inside] * depths, axis=1) / total[inside]
    return (float(z.max()), np.flatnonzero(inside)[z.argmax()]) if pick else float(z.max())


def motion_bounds(model, runs):
    """One stable camera envelope for the trial, following the root horizontally."""
    bounds = np.array([[np.inf]*3, [-np.inf]*3])
    poses = model["poses"]
    root = poses[:, 0, :, 3]
    offset = (root - root[0]) * np.array([1, 0, 1], np.float32)
    vertices = model["vertices"].reshape(-1, 3)
    for group, first, count in runs:
        points = vertices[first:first+count]
        low, high = points.min(axis=0), points.max(axis=0)
        pose = poses[:, group]
        rot = pose[:, :, :3]
        centers = rot @ ((low+high)*.5) + pose[:, :, 3] - offset
        half = np.abs(rot) @ ((high-low)*.5)
        bounds[0] = np.minimum(bounds[0], np.min(centers-half, axis=0))
        bounds[1] = np.maximum(bounds[1], np.max(centers+half, axis=0))
    w, h, d = bounds[1]-bounds[0]
    return bounds.mean(axis=0), max(1.45, h*1.10), max(.5, math.hypot(w, d)*1.03)


def _vertex_light(normals, rotation):
    """Fallback for contexts without GLSL, using the same key and fill."""
    n = normals.reshape(-1, 3) @ rotation.T
    n[n[:, 2] < 0] *= -1

    def light(vector):
        axis = np.asarray(vector, dtype=np.float32)
        return np.maximum(0, n @ (axis / np.linalg.norm(axis)))

    return np.sqrt(.17 + .55 * light((-.42, .61, .69)) + .18 * light((.72, -.12, .66)) + .04 * n[:, 2])


_MODEL_JOINTS = {
    **SELECTABLE, "RPatella": "right_knee", "LPatella": "left_knee",
    **{level: "lumbar" for level in ("L4_L5", "L3_L4", "L2_L3", "L1_L2", "L1_T12")},
}


@lru_cache(maxsize=1)
def _joint_disc():
    angles = np.linspace(0, math.tau, 25, dtype=np.float32)
    rim = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.stack((np.zeros_like(rim[:-1]), rim[:-1], rim[1:]), axis=1).reshape(-1, 2)


class ModelView(Orbit, QOpenGLWidget):
    """Draw native OpenSim meshes with per-fragment lighting and a CPU fallback."""

    picked = Signal(str)
    muscle_picked = Signal(str)

    def __init__(self):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.start_view()
        self.model = None
        self._bone_atlas = self._geometry = None
        self.bone_atlas_available = self.shoulder_available = False
        self._bone_mode = None
        self.joints = {"right_knee"}
        self._picked_joint = {}
        self.hits = {}
        self.index = 0
        self.insets = (0, 0)
        self.layers(None)
        self.setToolTip("滚轮在鼠标处缩放，左键拖动旋转，右键拖动平移，双击复位")

    def load(self, data):
        self.layers(None)
        self._picked_joint.clear()
        self.model, self.index = data, 0
        self.center, self.span, self.breadth = motion_bounds(data, self._mesh_runs(data))
        self._bone_atlas = None
        if "_bone_display" in data:
            self._bone_atlas = data["_bone_display"]
        elif "bone_joint_centers" in data:
            from .lab_bone_atlas import register
            self._bone_atlas = register(data)
        self.bone_atlas_available = self._bone_atlas is not None
        self.shoulder_available = self.bone_atlas_available and self._bone_atlas.shoulder_poses is not None
        self._bone_mode = None
        self.set_bone_atlas()
        self.reset_view()

    @staticmethod
    def _mesh_runs(record):
        groups = record["group"]
        boundaries = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
        return [(int(groups[a]), int(3 * a), int(3 * (b - a))) for a, b in pairwise(boundaries)]

    @property
    def shoulder_active(self):
        return bool(self._bone_mode and self._bone_mode[1])

    def set_bone_atlas(self, enabled=True, shoulder=True):
        """Switch only the drawing buffers. Camera and joint readouts retain native coordinates."""
        enabled = bool(enabled and self.bone_atlas_available)
        shoulder = bool(enabled and shoulder and self.shoulder_available)
        if self.model is None or self._bone_mode == (enabled, shoulder):
            return
        self._bone_mode = enabled, shoulder
        self._geometry = self._bone_atlas.display(shoulder) if enabled else self.model
        self._runs = self._mesh_runs(self._geometry)
        self._cached_index = -1
        self._clear_skin_frame()
        self.update()

    def _clear_skin_frame(self):
        self._skin_index = -1
        self._posed = self._pigment = self._pigment_key = None

    def layers(self, skin, picker=None, paths=(), colors=None):
        changed = skin is None or skin is not self.skin
        if changed:
            self._clear_skin_frame()
        elif colors is not self.color_source:
            self._pigment = self._pigment_key = None
        self.skin, self.path_keys = skin, paths
        self.color_source, self.color_mode = colors, picker.color_mode if picker else "natural"
        self.draw_bones = picker is None or picker.bones
        self._all_joints = bool(picker and picker.joints)
        self.draw_joints = self._all_joints
        self.hits = {}
        self.highlight = picker.focus if picker else ""
        # Visibility changes affect draw indices only. Keep a single selection
        # snapshot even when the picker mutates its checked set in place.
        selection = ((frozenset(picker.selected), picker.bellies, picker.tendons, self.highlight)
                     if skin is not None and picker.muscles else None)
        if changed or selection != self._subset_key:
            self.subsets = skin.indices(*selection) if selection else ()
            self._subset_key = selection
        self.update()

    def _skin_frame(self):
        if self._skin_index != self.index:
            self._posed = self.skin.pose(self.index, shoulder=self.shoulder_active)
            self._skin_index = self.index
        key = self.index, self.color_mode, getattr(self.color_source, "shoulder_active", False)
        if self._pigment_key != key:
            self._pigment = self.color_source.colors(self.index, self.color_mode) if self.color_source else None
            self._pigment_key = key
        return self._posed

    def _pick_skin(self, cursor):
        offset = self._offset(cursor) / self._scale()
        rotation, center = self.rotation(), self._view_center()
        vertices = self._skin_frame()[0]
        best = -np.inf
        key = None
        for _, _, faces, owner in self.subsets:
            match = _surface_depth(vertices[faces], rotation, center, offset, pick=True)
            if match is not None and match[0] > best:
                best = match[0]
                key = self.skin.atlas["keys"][owner[match[1]]]
        if key and self.draw_bones:
            if self._cached_index != self.index:
                self._cache_frame()
            bone = _surface_depth(self._vertices, rotation, center, offset)
            if bone is not None and bone > best:
                return
        return key

    def reset_view(self):
        self.press = self._pan = self._pivot = None
        self.setCursor(Qt.OpenHandCursor)
        self._focus = np.zeros(3)
        super().reset_view()

    def set_insets(self, right, bottom):
        if self.insets != (right, bottom):
            self.insets = right, bottom
            self.update()

    def _viewport(self):
        return max(1, self.width()-self.insets[0]), max(1, self.height()-self.insets[1])

    def _scale(self):
        width, height = self._viewport()
        return self.zoom * min(height / self.span, width / self.breadth)

    def _view_center(self):
        root = self.model["poses"][:, 0, :, 3]
        return self.center + self._focus + (root[self.index] - root[0]) * [1, 0, 1]

    def _offset(self, cursor):
        width, height = self._viewport()
        return np.array([cursor.x() - width / 2, height / 2 - cursor.y(), 0.0])

    def wheelEvent(self, event):
        if self.model is None or self.press is not None or self._pan is not None:
            return
        before = self._scale()
        self.zoom = max(0.4, min(12.0, self.zoom * math.exp(event.angleDelta().y() / 1200)))
        delta = self._offset(event.position())
        self._focus += self.rotation().T @ delta * (1 / before - 1 / self._scale())
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        if self.model is None or self.press is not None or self._pan is not None:
            return
        if event.button() == Qt.RightButton:
            self._pan = event.position()
            self.setCursor(Qt.SizeAllCursor)
            return
        super().mousePressEvent(event)
        if self.press is not None and self.zoom > 1:
            if self._cached_index != self.index:
                self._cache_frame()
            rotation = self.rotation()
            offset = self._offset(self.press) / self._scale()
            depth = _surface_depth(self._vertices, rotation, self._view_center(), offset)
            if depth is not None:
                offset[2] = depth
                self._pivot = self._focus + rotation.T @ offset, offset

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            change = self._offset(event.position()) - self._offset(self._pan)
            self._focus -= self.rotation().T @ change / self._scale()
            self._pan = event.position()
            self.update()
            return
        super().mouseMoveEvent(event)
        if self._pivot is not None:
            anchor, offset = self._pivot
            self._focus = anchor - self.rotation().T @ offset

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton and self._pan is not None:
            self._pan = None
            self.setCursor(Qt.OpenHandCursor)
        elif event.button() == Qt.LeftButton:
            self._pivot = None
            click = self.press is not None and (self.press - event.position()).manhattanLength() < 5
            self.press = None
            self.setCursor(Qt.OpenHandCursor)
            if not click:
                return
            if self.draw_joints and self.hits:
                distances = {key: math.hypot(p.x() - event.position().x(), p.y() - event.position().y())
                             for key, p in self.hits.items()}
                nearest = min(distances, key=distances.get)
                if distances[nearest] <= (9 if self.subsets else 14):
                    group = _MODEL_JOINTS[nearest]
                    self._picked_joint[group] = nearest
                    self.picked.emit(group)
                    self.update()
                    return
            if self.subsets:
                key = self._pick_skin(event.position())
                if key:
                    self.muscle_picked.emit(str(key))

    def _cache_frame(self):
        # Transform a contiguous bone at a time. Expanding one 3x4 matrix
        # per triangle is needlessly expensive on the detailed atlas.
        vertices = self._geometry["vertices"]
        src = vertices.reshape(-1, 3)
        self._vertices = np.empty_like(vertices, order="C")
        dst = self._vertices.reshape(-1, 3)
        poses = self._geometry["poses"][self.index]
        for group, first, count in self._runs:
            section = slice(first, first + count)
            np.matmul(src[section], poses[group, :, :3].T, out=dst[section])
            dst[section] += poses[group, :, 3]
        self._normals = world_normals(self._geometry, self.index, self._vertices)
        self._cached_index = self.index

    def initializeGL(self):
        self.gl = ct.WinDLL("opengl32.dll")
        self.gl.glEnable(0x0B71)  # depth test
        self.gl.glShadeModel(0x1D01)  # GL_SMOOTH interpolates vertex colors, never positions.
        self._program = _bone_shader()

    def _draw_lit(self, rotation, center, factor):
        gl = self.gl
        v = self._geometry["vertices"]
        n = self._geometry.get("normals")
        if (
            self._program is None
            or n is None
            or n.shape != v.shape
            or not all(a.dtype == np.float32 and a.flags.c_contiguous for a in (v, n))
            or not self._program.bind()
        ):
            return False
        transforms = _view_matrices(self._geometry["poses"][self.index], rotation, center)
        gl.glMatrixMode(0x1701)  # projection
        gl.glPushMatrix()
        gl.glLoadIdentity()
        gl.glScalef(*map(ct.c_float, factor))
        gl.glMatrixMode(0x1700)  # modelview
        gl.glPushMatrix()
        gl.glEnableClientState(0x8074)  # vertex
        gl.glEnableClientState(0x8075)  # normal
        try:
            gl.glColor3f(*map(ct.c_float, (1., .963, .889)))
            gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(v.ctypes.data))
            gl.glNormalPointer(0x1406, 0, ct.c_void_p(n.ctypes.data))
            for body, first, count in self._runs:
                gl.glLoadMatrixf(ct.c_void_p(transforms[body].ctypes.data))
                gl.glDrawArrays(4, first, count)
        finally:
            gl.glDisableClientState(0x8075)
            gl.glDisableClientState(0x8074)
            gl.glPopMatrix()
            gl.glMatrixMode(0x1701)
            gl.glPopMatrix()
            gl.glMatrixMode(0x1700)
            self._program.release()
        return True

    def _draw_skin(self, rotation, center, factor):
        """One indexed mesh per visible material. Keep the same depth buffer as the native bones."""
        if not self.subsets:
            return
        gl = self.gl
        vertices, normals = self._skin_frame()
        lit = self._program is not None and self._program.bind()
        material = getattr(self.color_source, "material", None)
        # Explicit location and a float pair avoid the ambiguous QColor overload.
        location = self._program.uniformLocation("tissue") if lit and material is not None else -1
        textured = location >= 0
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = -rotation @ center
        matrix = np.ascontiguousarray(matrix.T)
        gl.glMatrixMode(0x1701)
        gl.glPushMatrix()
        gl.glLoadIdentity()
        gl.glScalef(*map(ct.c_float, factor))
        gl.glMatrixMode(0x1700)
        gl.glPushMatrix()
        gl.glLoadMatrixf(ct.c_void_p(matrix.ctypes.data))
        gl.glEnableClientState(0x8074)
        gl.glEnableClientState(0x8075 if lit else 0x8076)
        try:
            gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(vertices.ctypes.data))
            if lit:
                gl.glNormalPointer(0x1406, 0, ct.c_void_p(normals.ctypes.data))
            else:
                shade = _vertex_light(normals, rotation)
            if textured:
                gl.glEnableClientState(0x8078)  # GL_TEXTURE_COORD_ARRAY
                gl.glTexCoordPointer(4, 0x1406, 0, ct.c_void_p(material.ctypes.data))
            for tendon, active, faces, _ in self.subsets:
                if textured:
                    self._program.setUniformValue(location, 2.0 if tendon else 1.0, float(active))
                rgb = (.96, .92, .84) if tendon else NATURAL_RGB
                if active:
                    rgb = (.99, .94, .85) if tendon else (.86, .42, .32)
                elif self.highlight:
                    rgb = (.92, .89, .83) if tendon else (.74, .58, .54)
                tint = None if tendon else self._pigment
                if tint is not None and self.highlight and not active:
                    tint = tint * .76 + .19
                if lit and tint is not None:
                    gl.glEnableClientState(0x8076)
                    gl.glColorPointer(3, 0x1406, 0, ct.c_void_p(tint.ctypes.data))
                elif lit:
                    gl.glDisableClientState(0x8076)
                    gl.glColor3f(*map(ct.c_float, rgb))
                else:
                    base = rgb if tint is None else tint
                    if material is not None and not tendon:
                        weight = material[:, 3:4]
                        base = (1 - weight) * base + weight * np.array([.96, .92, .84], np.float32)
                    color = np.ascontiguousarray(shade[:, None] * base, dtype=np.float32)
                    gl.glColorPointer(3, 0x1406, 0, ct.c_void_p(color.ctypes.data))
                gl.glDrawElements(4, faces.size, 0x1405, ct.c_void_p(faces.ctypes.data))
        finally:
            if textured:
                gl.glDisableClientState(0x8078)
                self._program.setUniformValue(location, 0.0, 0.0)
            gl.glDisableClientState(0x8076)
            if lit:
                gl.glDisableClientState(0x8075)
            gl.glDisableClientState(0x8074)
            gl.glPopMatrix()
            gl.glMatrixMode(0x1701)
            gl.glPopMatrix()
            gl.glMatrixMode(0x1700)
            if lit:
                self._program.release()

    def _draw_paths(self, rotation, center, factor):
        from .lab_anatomy import path_points
        gl = self.gl
        gl.glLineWidth(ct.c_float(2.0))
        gl.glPointSize(ct.c_float(7.0))
        for i, key in enumerate(self.path_keys):
            xyz = path_points(self.skin.tracks, key, self.index)
            if len(xyz) < 2:
                continue
            points = ((xyz - center) @ rotation.T) * factor
            gl.glColor3f(*map(ct.c_float, ((.08,.25,.29), (.04,.58,.61), (.45,.30,.65))[i % 3]))
            for kind, part in ((3, points), (0, points[[0, -1]])):
                gl.glBegin(kind)
                for point in part:
                    gl.glVertex3f(*map(ct.c_float, point))
                gl.glEnd()
        gl.glLineWidth(ct.c_float(1.0))
        gl.glPointSize(ct.c_float(1.0))

    def _draw_fallback(self, rotation, center, factor):
        gl = self.gl
        if self._cached_index != self.index:
            self._cache_frame()
        v = (self._vertices - center.astype(np.float32)) @ rotation.T
        shade = _vertex_light(self._normals, rotation)
        color = shade[:, None] * np.array([[0.99, 0.96, 0.89]], np.float32)
        v = np.ascontiguousarray(v * factor.astype(np.float32), dtype=np.float32)
        color = np.ascontiguousarray(color, dtype=np.float32)
        gl.glEnableClientState(0x8074)
        gl.glEnableClientState(0x8076)
        gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(v.ctypes.data))
        gl.glColorPointer(3, 0x1406, 0, ct.c_void_p(color.ctypes.data))
        gl.glDrawArrays(4, 0, v.size // 3)
        gl.glDisableClientState(0x8076)
        gl.glDisableClientState(0x8074)

    def _draw_joint_markers(self, rotation, center, factor, width, height):
        """Batch circular overlays in logical pixels, with selected markers on top."""
        gl = self.gl
        regular, active = [], []
        for name, joint in _MODEL_JOINTS.items():
            if name not in self.model:
                continue
            x, y, _ = (rotation @ (self.model[name][self.index] - center)) * factor
            if not (-1 <= x <= 1 and -1 <= y <= 1):
                continue
            chosen = joint in self.joints and self._picked_joint.get(joint, name if name in SELECTABLE else "") == name
            if self._all_joints or chosen or (not self.subsets and name in SELECTABLE):
                self.hits[name] = QPointF((1 + x) * width / 2, (1 - y) * height / 2)
            if chosen:
                active.append((x, y))
            elif self._all_joints:
                regular.append((x, y))

        disc = _joint_disc() * np.array([2 / width, 2 / height], np.float32)
        gl.glEnableClientState(0x8074)
        try:
            for points, layers in (
                (regular, ((4.5, (.18, .19, .20)), (3., (1., 1., 1.)))),
                (active, ((8., (1., 1., 1.)), (6.7, (.73, .47, .10)), (4., (.16, .14, .10)))),
            ):
                if not points:
                    continue
                centers = np.asarray(points, np.float32)[:, None, :]
                for radius, rgb in layers:
                    vertices = np.ascontiguousarray(centers + radius * disc)
                    gl.glColor3f(*map(ct.c_float, rgb))
                    gl.glVertexPointer(2, 0x1406, 0, ct.c_void_p(vertices.ctypes.data))
                    gl.glDrawArrays(4, 0, vertices.size // 2)
        finally:
            gl.glDisableClientState(0x8074)

    def paintGL(self):
        gl = self.gl
        width, height = self._viewport()
        dpr = self.devicePixelRatioF()
        gl.glViewport(0, round(self.insets[1]*dpr), round(width*dpr), round(height*dpr))
        gl.glClearColor(*[ct.c_float(1) for _ in range(4)])
        gl.glEnable(0x0B71)
        gl.glDepthMask(1)
        gl.glDisable(0x0C11)
        gl.glClear(0x4100)
        if self.model is None:
            return
        # Rotate every triangle and overlay from one immutable frame. Never
        # accumulate vertex transforms across drag events.
        rotation = self.rotation()
        center = self._view_center()
        scale = 2 * self._scale() / height
        aspect = height / width
        factor = np.array([scale * aspect, scale, -0.14])
        gl.glColor3f(*map(ct.c_float, (0.90, 0.90, 0.88)))
        gl.glBegin(1)
        for i in np.arange(-1, 1.01, 0.25):
            for point in ((i, 0, -1), (i, 0, 1), (-1, 0, i), (1, 0, i)):
                coord = (rotation @ (np.asarray(point) - [0, self.center[1], 0] - self._focus)) * factor
                gl.glVertex3f(*map(ct.c_float, coord))
        gl.glEnd()
        if self.draw_bones and not self._draw_lit(rotation, center, factor):
            self._draw_fallback(rotation, center, factor)
        self._draw_skin(rotation, center, factor)
        self.hits = {}
        gl.glDisable(0x0B71)
        if self.path_keys:
            self._draw_paths(rotation, center, factor)
        if self.draw_joints:
            self._draw_joint_markers(rotation, center, factor, width, height)
        gl.glEnable(0x0B71)


def scale_ticks(lo, hi, height):
    """Keep the zero line without crowding nearby labels on an asymmetric trace."""
    if height < 40:
        return lo, hi
    zero_inside = lo < 0 < hi
    middle = 0.0 if zero_inside and min(-lo, hi) * height / (hi - lo) >= 20 else (lo + hi) * 0.5
    return lo, middle, hi


@dataclass(frozen=True)
class CurveStyle:
    color: str
    shape: int = 0
    dash: tuple[int, ...] = ()


# Stable colors by side and joint. Line patterns distinguish motion axes.
_TONES = {
    "left": (
        "#10554d",
        "#138475",
        "#275c42",
        "#43824e",
        "#007164",
        "#345f51",
        "#50803c",
        "#247d86",
        "#276c30",
    ),
    "right": (
        "#873815",
        "#c05220",
        "#8c2d38",
        "#b64c55",
        "#ae360a",
        "#8b5027",
        "#a76707",
        "#c13941",
        "#794527",
    ),
    "": ("#513963", "#806199", "#735173", "#69518a", "#503c53", "#854993", "#754560", "#4e4658", "#775595"),
}
_JOINTS = ("hip", "knee", "ankle", "shoulder", "elbow", "wrist", "heel", "bigtoe", "forearm")
_MIDLINE = (
    "pelvis",
    "head",
    "neck",
    "hip_marker",
    "L5_S1",
    "L4_L5",
    "L3_L4",
    "L2_L3",
    "L1_L2",
    "L1_T12",
    "Abs",
)
_DASHES = ((), (6, 3), (2, 2), (7, 2, 1, 2))


@lru_cache(maxsize=512)
def curve_style(item):
    """Use catalogue metadata for both marker and OpenSim coordinates."""
    side, _, part = item.joint.rpartition("_")
    if side not in _TONES:
        side = ""
    axis = item.coordinate or item.field
    if side and part in _JOINTS:
        index = _JOINTS.index(part)
    elif item.joint == "lumbar" or part in _MIDLINE:
        key = next((name for name in _MIDLINE if axis.startswith(name + "_")), part)
        index = _MIDLINE.index(key) if key in _MIDLINE else 0
    else:
        # Unknown native coordinates have no reliable anatomical semantics.
        h = blake2s(axis.encode(), digest_size=3).digest()
        return CurveStyle(
            f"#{64 + h[0] % 72:02x}{48 + h[1] % 50:02x}{80 + h[2] % 72:02x}", 0, _DASHES[h[2] % 4]
        )

    name = axis.removesuffix("_l").removesuffix("_r")
    direction = 0
    if name.endswith(("_adduction", "_add", "_dev", "_bending", "_Bending", "_list", "_r2", "_vx_m_s")):
        direction = 1
    elif name.endswith(("_rotation", "_rot", "_r3", "_vy_m_s")):
        direction = 2
    elif name.endswith("_vz_m_s"):
        direction = 3
    tone = _TONES[side][index % len(_TONES[side])]
    if direction:
        color = QColor(tone)
        tone = QColor.fromHsv((color.hue() + (0, 17, -17, 36)[direction]) % 360,
                              color.saturation(), min(192, color.value() + 24)).name()
    return CurveStyle(tone, dash=_DASHES[direction])


def curve_key(p, style, x, y):
    """Shared line and point swatch for legend and selector."""
    stroke = pen(style.color, 1.6)
    if style.dash:
        stroke.setDashPattern(style.dash)
    p.setPen(stroke)
    p.drawLine(QPointF(x, y), QPointF(x + 19, y))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(style.color))
    p.drawEllipse(QPointF(x + 22, y), 2.7, 2.7)


@lru_cache(maxsize=512)
def curve_icon(style):
    from PySide6.QtGui import QIcon, QPixmap

    pic = QPixmap(56, 30)
    pic.setDevicePixelRatio(2)
    pic.fill(Qt.transparent)
    with QPainter(pic) as p:
        p.setRenderHint(QPainter.Antialiasing)
        curve_key(p, style, 1, 7.5)
    return QIcon(pic)


@lru_cache(maxsize=512)
def muscle_style(index):
    colors = ("#593d94", "#15858c", "#b34171", "#767534")
    if index < len(colors):
        return CurveStyle(colors[index])
    return CurveStyle(QColor.fromHsv(int(index * 137.508) % 360, 178, 149 + index % 4 * 15).name())


def fit_curve_name(title, metrics, width):
    """Retain side, joint and axis when many curves share a narrow legend."""
    if metrics.horizontalAdvance(title) <= width:
        return title
    compact = title.replace(" · ", "").replace(" / ", "")
    for long, short in (
        ("内收外展", "收展"),
        ("内收与外展", "收展"),
        ("内旋外旋", "旋转"),
        ("内旋与外旋", "旋转"),
        ("背屈跖屈", "屈伸"),
        ("背屈与跖屈", "屈伸"),
        ("内翻外翻", "翻转"),
        ("内翻与外翻", "翻转"),
        ("屈伸夹角", "夹角"),
        ("躯干与大腿夹角", "夹角"),
        ("小腿与足轴夹角", "夹角"),
        ("前臂与手掌夹角", "夹角"),
        ("竖直速度", "Y速度"),
    ):
        compact = compact.replace(long, short)
    return metrics.elidedText(compact, Qt.ElideMiddle, max(0, int(width)))


class CurveLegend(QWidget):
    """Keep the readings visible when several curves share a narrow chart."""

    def __init__(self):
        super().__init__()
        self.entries = []
        self.styles = ()
        self.columns = self.capacity = 1
        self.page = 0
        self.setFixedHeight(27)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def set_entries(self, entries, styles=()):
        if self.entries == entries and self.styles == styles:
            return
        changed = len(entries) != len(self.entries)
        self.entries = entries
        self.styles = styles
        if changed:
            self.page = 0
            self._fit()
        text = "\n".join(f"{title}   {reading}" for title, reading in entries)
        self.setAccessibleName(text)
        self.setToolTip(("点击页码或滚轮翻页\n" if len(entries) > self.capacity else "") + text[:1400])
        self.update()

    def resizeEvent(self, event):
        self._fit()
        super().resizeEvent(event)

    def _fit(self):
        count = max(1, len(self.entries))
        slots = max(1, self.width() // 130)
        self.margin = 52 if count > 2 * slots else 0
        slots = max(1, (self.width() - self.margin) // 130)
        rows = min(2, math.ceil(count / slots))
        self.columns = min(slots, math.ceil(count / rows))
        self.capacity = self.columns * rows
        self.page = min(self.page, (count - 1) // self.capacity)
        self.setCursor(Qt.PointingHandCursor if self.margin else Qt.ArrowCursor)
        self.setFixedHeight(27 + 21*(rows-1))

    def turn_page(self, step):
        self.page = (self.page + step) % max(1, math.ceil(len(self.entries) / self.capacity))
        self.update()

    def mousePressEvent(self, event):
        if self.margin:
            self.turn_page(-1 if event.button() == Qt.RightButton else 1)

    def wheelEvent(self, event):
        if self.margin:
            self.turn_page(-1 if event.angleDelta().y() > 0 else 1)
            event.accept()
        else:
            event.ignore()

    def paintEvent(self, event):
        if not self.entries:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            font = p.font()
            font.setPixelSize(13)
            p.setFont(font)
            fm = p.fontMetrics()
            # A nominal value width keeps labels still during playback.
            width = min(
                (self.width() - self.margin) / self.columns,
                max(fm.horizontalAdvance(title) for title, _ in self.entries) + 106,
            )
            if self.margin:
                p.setPen(QColor("#676761"))
                p.drawText(QRectF(self.width()-self.margin, 0, self.margin, self.height()), Qt.AlignCenter,
                           f"{self.page+1}/{math.ceil(len(self.entries)/self.capacity)} ›")
            offset = self.page * self.capacity
            for index in range(offset, min(len(self.entries), offset + self.capacity)):
                title, reading = self.entries[index]
                row, column = divmod(index - offset, self.columns)
                left = column * width
                top = 21 * row
                style = self.styles[index]
                curve_key(p, style, left + 1, top + 13.5)
                value_width = max(fm.horizontalAdvance(reading), fm.horizontalAdvance("−99.9"))
                space = width - 36
                show_reading = space >= value_width + 7 + min(fm.horizontalAdvance(title), fm.horizontalAdvance("左髋屈伸"))
                max_label = space - value_width - 7 if show_reading else space
                title = fit_curve_name(title, fm, max_label)
                p.setPen(QColor("#353531"))
                p.drawText(
                    QRectF(left + 32, top, max_label, 27), Qt.AlignLeft | Qt.AlignVCenter, title
                )
                if show_reading:
                    p.setPen(QColor(style.color))
                    p.drawText(
                        QRectF(left + 39 + fm.horizontalAdvance(title), top, value_width + 3, 27),
                        Qt.AlignLeft | Qt.AlignVCenter,
                        reading,
                    )


def trace_path(samples, x, y):
    path = QPainterPath()
    gap = True
    for t, v in samples:
        if v is None or not math.isfinite(v):
            gap = True
            continue
        (path.moveTo if gap else path.lineTo)(x(t), y(v))
        gap = False
    return path


class Trace(QWidget):
    rangeChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.samples = []
        self.overlays = []
        self.styles = ()
        self.cursor = None
        self.include_zero = True
        self.show_time = True
        self.marker_time = None
        self.secondary = None
        self.reserve_right = False
        self.window = self.domain = self._drag_start = None
        self.setToolTip("滚轮缩放时间，右键拖动平移，双击还原")
        self.setMinimumHeight(86)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def bounds(self):
        return self.window or ((self.samples[0][0], self.samples[-1][0]) if self.samples else (0., 10.))

    def time_at(self, x):
        a, b = self.bounds()
        return a + (b-a) * np.clip((x-56)/self.span_pixels(), 0., 1.)

    def span_pixels(self):
        return max(1, self.width() - (112 if self.secondary is not None or self.reserve_right else 80))

    def set_range(self, window):
        self.window = window
        self.update()

    def reveal(self, stamp):
        if self.window and not self.window[0] <= stamp <= self.window[1]:
            span = self.window[1] - self.window[0]
            self._adjust(stamp - span*.5, span)

    def _adjust(self, start, length):
        if not self.samples:
            return
        lo, hi = self.domain or (self.samples[0][0], self.samples[-1][0])
        length = min(hi-lo, max(.05, length))
        left = max(lo, min(start, hi-length))
        self.set_range((left, left+length) if length < hi-lo-1e-8 or self.domain else None)
        self.rangeChanged.emit(self.window)

    def zoom(self, factor, pivot=None):
        if not self.samples:
            return
        a, b = self.bounds()
        if pivot is None:
            pivot = self.cursor if self.cursor is not None and a <= self.cursor <= b else (a+b)*.5
        self._adjust(pivot-(pivot-a)*factor, (b-a)*factor)

    def wheelEvent(self, event):
        if self.samples and event.angleDelta().y():
            self.zoom(2. ** (-event.angleDelta().y()/360.), self.time_at(event.position().x()))
            event.accept()
        else:
            event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset_range()

    def reset_range(self):
        self.set_range(None)
        self.rangeChanged.emit(None)

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton and self.samples:
            self._drag_start = event.position().x(), self.bounds()

    def mouseMoveEvent(self, event):
        if self._drag_start and event.buttons() & Qt.RightButton:
            x, (a,b) = self._drag_start
            self._adjust(a + (x-event.position().x()) * (b-a) / self.span_pixels(), b-a)

    def mouseReleaseEvent(self, event):
        self._drag_start = None

    def limits(self, left, right):
        values = [v for line in (self.samples, *self.overlays) for t, v in line
                  if left <= t <= right and v is not None and math.isfinite(v)] or [0.0]
        lo, hi = min(values), max(values)
        if self.include_zero and self.window is None:
            lo, hi = min(0., lo), max(0., hi)
        else:
            margin = max(.001, max(abs(hi), abs(lo)) * .0002, (hi-lo)*.08)
            lo, hi = lo - margin, hi + margin
        return lo, hi if hi > lo else lo + 1.

    def paintEvent(self, event):
        left, right = self.bounds()
        bottom = self.height() - (28 if self.show_time else 10)
        width = self.span_pixels()

        def x(t):
            return 56 + width * (t-left) / max(1.e-6, right-left)

        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setFont(QFont("Segoe UI", 9))
            precision = 1 if right-left >= .5 else 2 if right-left >= .05 else 3
            for t in np.linspace(left, right, 6 if right > left else 1):
                p.setPen(pen("#f1f1ee", 1))
                p.drawLine(QPointF(x(t), 10), QPointF(x(t), bottom))
                if self.show_time:
                    p.setPen(QColor("#787870"))
                    p.drawText(QRectF(min(self.width()-68, x(t)-34), bottom+6, 68, 20),
                               Qt.AlignCenter, f"{t:.{precision}f} s")
            if self.cursor is not None and left <= self.cursor <= right:
                p.setPen(pen("#b19564", 1))
                p.drawLine(QPointF(x(self.cursor), 8), QPointF(x(self.cursor), bottom+4))
            for axis, graph in enumerate((self, self.secondary)):
                if graph is None:
                    continue
                lo, hi = graph.limits(left, right)
                def y(v):
                    return 10 + (bottom-10) * (hi-v)/(hi-lo)
                ticks = scale_ticks(lo, hi, bottom-10)
                if not axis and lo < 0 < hi and 0.0 not in ticks:
                    p.setPen(pen("#deded8", 1))
                    p.drawLine(QPointF(x(left), y(0)), QPointF(x(right), y(0)))
                styles = graph.styles or (CurveStyle("#2d302b", 0),)
                for v in ticks:
                    if not axis:
                        p.setPen(pen("#deded8" if v == 0 else "#edede8", 1))
                        p.drawLine(QPointF(x(left), y(v)), QPointF(x(right), y(v)))
                    p.setPen(QColor(styles[0].color if self.secondary else "#787870"))
                    places = 1 if hi-lo >= .2 else 2 if hi-lo >= .02 else 3
                    p.drawText(QRectF(self.width()-51 if axis else 0, y(v)-10, 51, 20),
                               (Qt.AlignLeft if axis else Qt.AlignRight) | Qt.AlignVCenter, f"{v:.{places}f}")
                p.save()
                p.setClipRect(QRectF(50, 1, width+12, bottom+7))
                for samples, style in zip((graph.samples, *graph.overlays), styles):
                    if not samples:
                        continue
                    stroke = pen(style.color, 1.9 if graph.overlays else 2.15)
                    if style.dash:
                        stroke.setDashPattern(style.dash)
                    p.setPen(stroke)
                    p.setBrush(Qt.NoBrush)
                    p.drawPath(trace_path(samples, x, y))
                    t = graph.marker_time if graph.marker_time is not None else graph.cursor
                    t = t if t is not None else samples[-1][0]
                    v = next((v for stamp, v in reversed(samples) if stamp == t and v is not None), None)
                    if v is not None and math.isfinite(v) and left <= t <= right:
                        p.setBrush(QColor(style.color))
                        p.setPen(pen("#fff", 1))
                        p.drawEllipse(QPointF(x(t), y(v)), 2.9, 2.9)
                p.restore()

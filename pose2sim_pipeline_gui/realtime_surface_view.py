"""Rigid display surfaces. Draws only the latest pose on the existing Qt OpenGL backend."""
from __future__ import annotations

import ctypes as ct

import numpy as np
from PySide6.QtCore import Qt, QPointF, QTimer, Signal
from PySide6.QtGui import QPainter, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .lab_canvas import _bone_shader, _view_matrices, pen
from .realtime_surfaces import bone_matrices


class SurfaceView(QOpenGLWidget):
    failed = Signal()

    def __init__(self, owner):
        super().__init__(owner)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        fmt = QSurfaceFormat()
        fmt.setVersion(2,1)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.owner = owner
        self.pose = self.parts = None
        self.gl = self.program = None
        self.paint_count = 0
        self.hide()

    def initializeGL(self):
        try:
            self.gl = ct.WinDLL("opengl32.dll")
            self.program = _bone_shader()
        except (OSError, AttributeError, RuntimeError):
            self.program = None
        if self.program is None:
            QTimer.singleShot(0, self, self.failed.emit)

    def _background(self, rotation, center, factor):
        gl = self.gl
        gl.glDisable(0x0B71)
        gl.glBegin(7)
        for y, color, edge in ((-1, (49, 59, 64), (-1,1)), (1, (76, 89, 93), (1,-1))):
            gl.glColor3ub(*color)
            for x in edge:
                gl.glVertex2i(x,y)
        gl.glEnd()
        if self.owner.show_ground and self.pose.floor:
            gl.glBegin(1)
            gl.glColor3ub(93, 107, 111)
            half = 1.5 * self.pose.size
            for n in range(-6,7):
                d = n*half/6
                for a,b in ((d, -half), (d, half), (-half,d), (half,d)):
                    p = (rotation @ np.array([a, -center[1], b]))*factor
                    p[0] += 2*self.owner.pan.x()/max(1, self.width())
                    p[1] -= 2*self.owner.pan.y()/max(1, self.height())
                    gl.glVertex3f(*map(ct.c_float,p))
            gl.glEnd()

    def paintGL(self):
        if self.program is None or self.pose is None or self.parts is None:
            return
        try:
            self._draw()
        except (RuntimeError, AttributeError, ValueError, ArithmeticError, OSError):
            self.program = None
            QTimer.singleShot(0, self, self.failed.emit)

    def _draw(self):
        gl = self.gl
        owner, pose = self.owner, self.pose
        h, w = max(1,self.height()), max(1,self.width())
        dpr = self.devicePixelRatioF()
        gl.glViewport(0,0,round(w*dpr),round(h*dpr))
        gl.glDepthMask(1)
        gl.glDisable(0x0C11)
        gl.glDisable(0x0BE2)
        gl.glDisable(0x0B44)
        gl.glClear(0x4100)
        gl.glMatrixMode(0x1701)
        gl.glLoadIdentity()
        gl.glMatrixMode(0x1700)
        gl.glLoadIdentity()
        rotation = owner.rotation() @ pose.view
        scale = min(h/2.24, w/2.08)*owner.zoom/pose.size
        center = pose.center + pose.view[1]*.05*pose.size
        factor = np.array([2*scale/w,2*scale/h,-.3/pose.size])
        self._background(rotation, center, factor)
        # Use the offline viewer's per-fragment lighting and the same 3x4 per-body contract.
        gl.glMatrixMode(0x1701)
        gl.glTranslatef(ct.c_float(2*owner.pan.x()/w),ct.c_float(-2*owner.pan.y()/h),ct.c_float(0))
        gl.glScalef(*map(ct.c_float, factor))
        gl.glMatrixMode(0x1700)
        gl.glEnable(0x0B71)
        gl.glDepthFunc(0x0201)
        if not self.program.bind():
            raise RuntimeError("三维绘制不可用")
        gl.glEnableClientState(0x8074)
        gl.glEnableClientState(0x8075)
        try:
            matrices = bone_matrices(pose)
            blocks = _view_matrices(np.asarray(list(matrices.values())), rotation, center)
            transforms = dict(zip(matrices, blocks))
            for name, tint, vertices, normals in self.parts:
                if name not in transforms:
                    continue
                gl.glLoadMatrixf(ct.c_void_p(transforms[name].ctypes.data))
                gl.glColor3f(*map(ct.c_float,tint))
                gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(vertices.ctypes.data))
                gl.glNormalPointer(0x1406, 0, ct.c_void_p(normals.ctypes.data))
                gl.glDrawArrays(4, 0, len(vertices))
        finally:
            gl.glDisableClientState(0x8074)
            gl.glDisableClientState(0x8075)
            self.program.release()
            gl.glDisable(0x0B71)
        self.paint_count += 1
        if owner.axes and pose.floor and w>135:
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                origin = QPointF(34,h-33)
                for j, color in enumerate(("#ffa390","#8de8c9","#9bc9ff")):
                    dx,dy,_ = rotation[:,j]
                    endpoint = origin+QPointF(float(dx)*21, -float(dy)*21)
                    painter.setPen(pen(color, 1.7))
                    painter.drawLine(origin,endpoint)
                    painter.drawText(endpoint+QPointF(3,2),"XYZ"[j])

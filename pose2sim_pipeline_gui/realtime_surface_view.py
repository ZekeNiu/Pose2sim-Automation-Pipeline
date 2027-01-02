"""Rigid display surfaces. Draws only the latest pose on the existing Qt OpenGL backend."""
from __future__ import annotations

import ctypes as ct

import numpy as np
from PySide6.QtCore import Qt, QPointF, QTimer, Signal
from PySide6.QtGui import QPainter, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .lab_canvas import _bone_shader, _view_matrices, pen
from .lab_muscle_colors import NATURAL_RGB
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
        self.packet = None
        self.gl = self.program = None
        self.paint_count = 0
        self.hide()

    def initializeGL(self):
        try:
            self.gl = ct.WinDLL("opengl32.dll")
            self.gl.glClearColor(*map(ct.c_float, (1., 1., 1., 1.)))
            self.program = _bone_shader()
        except (OSError, AttributeError, RuntimeError):
            self.program = None
        if self.program is None:
            QTimer.singleShot(0, self, self.failed.emit)

    def _background(self, pose, rotation, center, factor):
        gl = self.gl
        gl.glDisable(0x0B71)
        if self.owner.show_ground and pose.floor:
            gl.glBegin(1)
            gl.glColor3ub(229, 229, 224)
            half = 1.5 * pose.size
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
            if self.gl:
                self.gl.glClear(0x4100)
            return
        try:
            self._draw()
        except (RuntimeError, AttributeError, ValueError, ArithmeticError, OSError):
            self.program = None
            QTimer.singleShot(0, self, self.failed.emit)

    def _draw(self):
        gl = self.gl
        owner = self.owner
        packet = self.packet
        pose = self.pose if packet is None else packet[0].pose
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
        self._background(pose, rotation, center, factor)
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
            if packet is not None:
                self._muscle(pose, packet[1], packet[2])
            else:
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
                for j, color in enumerate(("#983f32","#20654a","#365f91")):
                    dx,dy,_ = rotation[:,j]
                    endpoint = origin+QPointF(float(dx)*21, -float(dy)*21)
                    painter.setPen(pen(color, 1.7))
                    painter.drawLine(origin,endpoint)
                    painter.drawText(endpoint+QPointF(3,2),"XYZ"[j])

    def _muscle(self, pose, geometry, frame):
        """A complete paired frame uses its own skeleton, depth buffer and tissue poses."""
        gl = self.gl
        # The worker uses normalized template space, X anterior and Z right.
        camera = self.owner.rotation() @ np.array([[0.,0.,-1.], [0.,1.,0.], [1.,0.,0.]])
        rotation = camera * pose.size
        center = np.array([0.,.95,0.])
        transforms = _view_matrices(frame["poses"], rotation, center)
        gl.glColor3f(*map(ct.c_float, (.945, .902, .810)))
        gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(geometry["vertices"].ctypes.data))
        gl.glNormalPointer(0x1406, 0, ct.c_void_p(geometry["normals"].ctypes.data))
        for index, first, count in geometry["runs"]:
            gl.glLoadMatrixf(ct.c_void_p(transforms[index].ctypes.data))
            gl.glDrawArrays(4, int(first), int(count))
        block = np.eye(4, dtype="f4")
        block[:3,:3], block[:3,3] = rotation, -rotation @ center
        matrix = np.ascontiguousarray(block.T)
        gl.glLoadMatrixf(ct.c_void_p(matrix.ctypes.data))
        gl.glVertexPointer(3, 0x1406, 0, ct.c_void_p(frame["points"].ctypes.data))
        gl.glNormalPointer(0x1406, 0, ct.c_void_p(frame["directions"].ctypes.data))
        location = self.program.uniformLocation("tissue")
        gl.glEnableClientState(0x8078)
        try:
            gl.glTexCoordPointer(4, 0x1406, 0, ct.c_void_p(geometry["material"].ctypes.data))
            for key, pigment, tissue in (("bellies", NATURAL_RGB, 1.), ("tendons", (.96,.92,.84), 2.)):
                self.program.setUniformValue(location, tissue, 0.)
                gl.glColor3f(*map(ct.c_float, pigment))
                faces = geometry[key]
                gl.glDrawElements(4, int(faces.size), 0x1405, ct.c_void_p(faces.ctypes.data))
        finally:
            gl.glDisableClientState(0x8078)
            self.program.setUniformValue(location, 0., 0.)

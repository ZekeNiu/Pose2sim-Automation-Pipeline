"""Chinese GUI pipeline wrapper for Pose2Sim."""

from __future__ import annotations

import sys

__version__ = "0.2.0"

if sys.platform == "win32":
    import locale
    import warnings

    # The OpenSim bindings pass UTF-8 paths to the native Windows C runtime.
    # Python's UTF-8 mode alone does not set the CRT file name encoding.
    try:
        locale.setlocale(locale.LC_CTYPE, ".UTF8")
    except locale.Error:
        warnings.warn("当前 Windows 运行库不支持 UTF-8 路径。请为应用和项目使用英文目录。", RuntimeWarning)


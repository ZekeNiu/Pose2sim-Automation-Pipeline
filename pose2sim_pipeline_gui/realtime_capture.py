"""Live source ownership and local recording. No dependency on widgets or pose models."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
import os
import shutil
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from . import paths, trial_group, trial_recordings
from .capture_store import _folder, _save
from .workspace import ProjectWorkspace


def new_measurement(names, existing=None):
    """Validate an existing destination, or reserve a new ordinary project without guessing geometry."""
    if not names or len(names) > 99 or len(set(names)) != len(names):
        raise ValueError("请核对机位数量与名称。")
    if existing is None:
        from .project_folders import available, create_folder

        if not paths.project_dir("实时监控").exists():
            create_folder("实时监控")
        key = "实时监控/现场_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        available(key)
        w = ProjectWorkspace(key)
        paths.workspace_path(w.project_dir).mkdir(exist_ok=False)
        w.create()
    else:
        w = existing
        paths.workspace_path(w.project_dir)
        if not w.project_dir.is_dir():
            raise ValueError("项目已移动，请重新选择。")
    sheet = trial_recordings.read_sheet(w.project_dir)
    if (
        w.status().is_batch
        or sheet.recordings
        or trial_recordings.protected(w, sheet)
        or (w.project_dir / "source/realtime").exists()
        or (w.project_dir / "source/captures").exists()
        or trial_recordings.inspect_sheet(w.project_dir, sheet) != trial_recordings.assess(sheet)
    ):
        raise ValueError("该项目已有采集资料、待核对文件或结果，请选择新项目。")
    if sheet.plan and list(sheet.plan) != list(names):
        raise ValueError("机位与已有项目不符，请核对机位顺序，或改为自动新建。")
    if not sheet.plan or not sheet.trial_id:
        trial_group.save_layout(
            w,
            dict(
                mode="capture",
                scope="static",
                cameras=[dict(name=name, angle=None, distance=None) for name in names],
            ),
        )
    return w


def source_key(source, identity=""):
    """Persist neither an RTSP URI nor its credentials."""
    if str(source).isdigit():
        key = "camera:" + (identity or str(int(source) % 100))
    else:
        uri = urlsplit(str(source))
        if uri.scheme not in ("rtsp", "rtsps") or not uri.hostname:
            raise ValueError("请输入摄像头编号或完整的 RTSP 地址。")
        key = f"{uri.scheme}://{uri.hostname}:{uri.port or 554}{uri.path}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class Frame:
    device: str
    index: int
    received: float
    stamp: float
    segment: str
    image: np.ndarray = field(repr=False, compare=False)
    meta: dict = field(default_factory=dict, compare=False)
    # Only comparable camera clocks carry a finite uncertainty.
    uncertainty: float = math.inf

    @property
    def key(self):
        return self.segment, self.index

    @property
    def margin(self):
        # An explicit, manually checked alignment is screened by nominal skew only.
        # Its physical uncertainty is still unknown in the saved measurement.
        return 0.0 if "manual_offset_s" in self.meta else self.uncertainty

    def evidence(self):
        return dict(
            index=self.index,
            received_s=self.received,
            time_s=self.stamp,
            segment=self.segment,
            uncertainty_s=self.uncertainty if math.isfinite(self.uncertainty) else None,
            meta=self.meta,
        )


class LocalClip:
    """Fragmented MP4 plus every host receipt. Media time follows actual frame spacing."""

    def __init__(self, directory, capture, device, image, fps):
        import av

        self.directory = directory
        directory.mkdir(exist_ok=False)
        h, w = image.shape[:2]
        if w % 2 or h % 2:
            raise ValueError("当前编码器要求偶数宽高，请在录像前调整分辨率。")
        self.shape = image.shape
        self.idle = threading.Event()
        self.idle.set()
        self.failure = ""
        self.meta = dict(
            capture=capture,
            device=device,
            timeSource="host_receive",
            clock="perf_counter_ns",
            config=dict(width=w, height=h, fps=fps, codec="mpeg4", audio=False),
            frames=0,
            firstNs=None,
            lastNs=None,
        )
        self.journal = (directory / "frames.jsonl").open("x", encoding="utf-8")
        self.last_sync = 0.0
        self.base = Fraction(1, 60000)
        self.first = None
        self.previous = -1
        try:
            self.container = av.open(
                str(directory / "video.mp4"),
                "w",
                format="mp4",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
            self.stream = self.container.add_stream("mpeg4", rate=Fraction(str(fps)).limit_denominator(1001))
            self.stream.width, self.stream.height = w, h
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = self.base
            self.stream.codec_context.max_b_frames = 0
            self.stream.codec_context.gop_size = max(1, round(fps))
            self.stream.bit_rate = min(80_000_000, max(2_000_000, round(w * h * fps * 0.28)))
            self.container.start_encoding()
        except Exception:
            self.journal.close()
            if hasattr(self, "container"):
                self.container.close()
            raise

    def write(self, frame):
        import av

        if frame.image.shape != self.shape:
            raise ValueError("画面尺寸发生变化，已停止该路写入。")
        if self.first is None:
            self.first = frame.received
        tick = round((frame.received - self.first) * 60000)
        if tick <= self.previous:
            raise ValueError("主机帧时间异常，已停止该路写入。")
        self.previous = tick
        image = av.VideoFrame.from_ndarray(frame.image, format="bgr24")
        image.pts, image.time_base = tick, self.base
        for packet in self.stream.encode(image):
            self.container.mux(packet)
        pts = round(tick * 1_000_000 / 60000)
        self.journal.write(
            json.dumps(
                dict(kind="sample", index=frame.index, host_ns=frame.meta["host_ns"], pts_us=pts, encoder_us=pts)
            )
            + "\n"
        )
        self.meta["frames"] += 1
        if frame.received - self.last_sync >= 1:
            self.journal.flush()
            os.fsync(self.journal.fileno())
            self.last_sync = frame.received
            if shutil.disk_usage(self.directory).free < (64 << 20):
                raise OSError("可用空间不足，已中止该路写入。")

    def close(self, reason=""):
        try:
            for packet in self.stream.encode(None):
                self.container.mux(packet)
        finally:
            try:
                self.container.close()
            finally:
                self.journal.close()
        if not self.meta["frames"]:
            raise ValueError("该路没有写入有效帧。")
        self.meta["reason"] = reason
        _save(self.directory / "meta.json", self.meta)


class _IdentityChanged(Exception):
    """A camera number alone must never authorize activating another device."""


class CameraSource:
    """Owner lives as long as the camera. Capture writes precede lossy preview updates."""

    _read_delays = (0.04, 0.12, 0.24)
    _reopen_delays = (0.3, 0.8)

    def __init__(self, source, title, identity="", fps=30, size=None, opener=None):
        from .live_sources import _open_camera

        self.source, self.title = str(source), title
        self.device = source_key(self.source, identity)
        self.identity_known = bool(identity)
        self._identity = identity
        # lab_devices falls back to a display-name hash if Windows didn't supply
        # a symbolic link. Such a name isn't a safe identity for reopening.
        self.can_reopen = False
        if self.source.isdigit() and identity and identity != hashlib.sha256(title.encode()).hexdigest():
            import cv2

            self.can_reopen = cv2.CAP_MSMF <= int(self.source) < cv2.CAP_MSMF + 100
        self.session_busy = lambda: False
        self.recovering = False
        self.recovery_note = ""
        self._reopen_times = deque()
        self.fps, self.size = fps, size
        self.requested_fps = fps
        self.driver_fps = None
        self.opener = opener or _open_camera
        self._default_opener = opener is None
        self.frames = deque(maxlen=5)
        self.segment = uuid4().hex
        self.error = ""
        self.latest = None
        self.read_count = 0
        self.written = 0
        self._lock = threading.Lock()
        self._clip = None
        self._close = threading.Event()
        self.thread = threading.Thread(target=self._run, name="MotionLab capture", daemon=True)

    def start(self):
        self.thread.start()

    def reconnect(self):
        """Manual retry only after the original reader released its capture handle."""
        with self._lock:
            if self._clip is not None or self.session_busy():
                raise ValueError("请先结束本次采集，再重新连接相机。")
            if not self.can_reopen or self._close.is_set():
                raise ValueError("无法核实原设备，请移除该路并从设备列表重新选择。")
            if self.thread.is_alive() or self.recovering:
                raise ValueError("相机尚未释放，请稍后重试。")
            self.error = ""
            self._begin_recovery()
            self._reopen_times.clear()
            self.thread = threading.Thread(target=self._run, args=(True,), name="MotionLab reconnect", daemon=True)
            self.thread.start()

    def _begin_recovery(self):
        self.recovering = True
        self.latest = None
        self.frames.clear()
        self.segment = uuid4().hex
        self.recovery_note = "读取中断，正在恢复相机"

    def _verify_identity(self):
        import cv2
        from .lab_devices import list_video_devices

        try:
            devices = list_video_devices()
        except Exception:
            raise _IdentityChanged("无法核对设备列表，请稍后重新连接。") from None
        matching = [d for d in devices if d.identity == self._identity]
        if (
            len(matching) != 1
            or int(self.source) != cv2.CAP_MSMF + matching[0].index
            or self._identity == hashlib.sha256(matching[0].name.encode()).hexdigest()
        ):
            raise _IdentityChanged("设备或编号已变化，请移除该路并重新选择原相机。")

    def _open(self, verify):
        import cv2

        if verify:
            self._verify_identity()
        if self._close.is_set() or (verify and self.session_busy()):
            return None
        kwargs = {"software_msmf": True} if verify and self.can_reopen and self._default_opener else {}
        cap = self.opener(self.source, self.requested_fps, self.size, **kwargs)
        try:
            if not cap.isOpened():
                cap.release()
                return None
            if verify:
                self._verify_identity()
            rate = cap.get(cv2.CAP_PROP_FPS)
            self.driver_fps = float(rate) if 0 < rate <= 500 else None
            self.fps = self.driver_fps or self.requested_fps
            return cap
        except Exception:
            cap.release()
            raise

    def _reopen(self):
        if not self.can_reopen:
            self.error = "读取中断，无法核实原设备。请移除该路并从设备列表重新选择。"
            return None
        while self._reopen_times and time.monotonic() - self._reopen_times[0] > 30:
            self._reopen_times.popleft()
        # Bound the total even for drivers which briefly produce one good frame.
        for delay in self._reopen_delays[len(self._reopen_times) :]:
            if self._close.wait(delay) or self.session_busy():
                break
            self._reopen_times.append(time.monotonic())
            try:
                cap = self._open(verify=True)
            except OSError:
                continue
            if cap is not None:
                return cap
        self.error = "相机未恢复，请检查连接和占用后重新连接相机。"
        return None

    def spec_problem(self):
        latest = self.latest
        if not latest or not self.source.isdigit():
            return ""
        w, h = latest.image.shape[1::-1]
        if self.size and self.size != (w, h):
            return f"请求 {self.size[0]} × {self.size[1]}，收到 {w} × {h}。请按实际支持的尺寸重新接入。"
        if self.driver_fps and abs(self.driver_fps - self.requested_fps) > max(1, self.requested_fps * 0.05):
            return f"请求 {self.requested_fps} 帧/秒，驱动回报 {self.driver_fps:.2f} 帧/秒。请重新选择。"
        return ""

    def _run(self, manual=False):
        cap = None
        try:
            cap = self._open(verify=manual)
            if cap is None:
                self.error = "打开失败，请检查权限、地址和设备占用"
                return
            attempts = 0
            while not self._close.is_set():
                try:
                    ok, image = cap.read()
                except Exception:
                    ok, image = False, None
                ns = time.perf_counter_ns()
                if self._close.is_set():
                    break
                if not ok or image is None or not image.size:
                    with self._lock:
                        if self._clip is not None:
                            self.error = self._clip.failure = "读取中断，该路录像已停止，请结束采集并核对原片。"
                            self._clip.meta["readFailure"] = dict(host_ns=ns, next_index=self.read_count)
                            break
                        if self.session_busy() or not self.source.isdigit():
                            self.error = "采集中断，请核对连接后重新接入。"
                            break
                        if not self.recovering:
                            self._begin_recovery()
                    if attempts < len(self._read_delays):
                        self._close.wait(self._read_delays[attempts])
                        attempts += 1
                    else:
                        cap.release()
                        cap = None
                        cap = self._reopen()
                        if cap is None:
                            break
                        attempts = 0
                    continue
                attempts = 0
                frame = Frame(
                    self.device,
                    self.read_count,
                    ns / 1e9,
                    ns / 1e9,
                    self.segment,
                    image,
                    dict(timeSource="host_receive", host_ns=ns),
                )
                self.read_count += 1
                with self._lock:
                    clip = self._clip
                    if clip is not None:
                        clip.idle.clear()
                if clip is not None:
                    try:
                        clip.write(frame)
                        if self._clip is clip:
                            self.written += 1
                    except Exception as exc:
                        self.error = clip.failure = f"录像写入失败（{type(exc).__name__}），已保留已录部分"
                        break
                    finally:
                        clip.idle.set()
                self.frames.append(frame)
                self.latest = frame
                if self.recovering:
                    self.recovery_note = "相机已恢复，请复核时间偏移与空间标定。"
                    self.recovering = False
        except _IdentityChanged as exc:
            self.error = str(exc)
        except Exception as exc:
            # Never expose credentials from a backend exception.
            self.error = f"相机读取失败（{type(exc).__name__}），请重新连接"
        finally:
            self.recovering = False
            if cap is not None:
                cap.release()

    def arm(self, capture):
        with self._lock:
            if problem := self.spec_problem():
                raise ValueError(problem)
            if (
                self.error
                or self.recovering
                or self.latest is None
                or time.perf_counter() - self.latest.received > 1
            ):
                raise ValueError(f"{self.title} 缺少实时画面，请检查连接。")
            if self._clip is not None:
                raise ValueError("该机位仍在录像。")
            self._clip = LocalClip(
                _folder(capture, self.device), capture, self.device, self.latest.image, self.fps
            )
            self._clip.meta["requested"] = (
                dict(size=self.size, fps=self.requested_fps) if self.source.isdigit() else {}
            )
            self._clip.meta["driverFps"] = self.driver_fps
            self.written = 0

    def detach(self):
        with self._lock:
            clip, self._clip = self._clip, None
        return clip

    def close(self):
        if self._clip is not None:
            raise RuntimeError("请先结束该路录像。")
        self._close.set()


def finish_clip(clip, store, error=""):
    """Run independently of the preview, including after its window is closed."""
    capture, device = clip.meta["capture"], clip.meta["device"]
    try:
        clip.idle.wait()
        error = clip.failure or error
        clip.close(error)
        if error:
            store.event(capture, device, kind="error", message=error)
        return store.finish_local(capture, device)
    except Exception as exc:
        with store._change(capture, mirror=True) as session:
            row = session["devices"][device]
            if row["state"] not in ("verified", "published"):
                row.update(state="error", message=f"电脑录像未核收，已保留暂存资料。{exc}")
        raise

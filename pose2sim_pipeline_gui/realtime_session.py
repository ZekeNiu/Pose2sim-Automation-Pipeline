"""One desktop session shared by the project page and the quick monitor."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import PureWindowsPath
import time
from uuid import uuid4

import numpy as np

from . import trial_recordings
from .capture_control import config, profiles, recommend, trial_key, KEYS
from .realtime_capture import new_measurement, finish_clip, CameraSource, Frame
from .realtime_engine import Timeline, Inference
from .realtime_records import MotionJournal


@dataclass
class View:
    device: str
    title: str
    camera: CameraSource | None = None
    frame: Frame | None = None
    count: int = 0
    last: float = 0
    issue: str = ""
    moved: int = 0

    def accept(self, ctl, now):
        d = self.device
        if self.camera is not None:
            f = self.camera.latest
            self.issue = self.camera.error or (self.camera.recovery_note if self.camera.recovering else "")
            if f is None or (self.frame and f.key == self.frame.key):
                return False
        else:
            p = ctl.phone(d)
            if not p.online:
                self.issue = "已断开，请检查手机"
                return False
            self.issue = "相机已暂停" if p.status.get("paused") else ""
            incoming = getattr(ctl.link, "frames", {}).get(d)
            if incoming is not None:
                received, sensor, idx, bgr, meta = incoming
                if received == self.last:
                    return False
                self.last = received
                mapped = ctl.map_frame(d, sensor) if meta.get("timeSource") == "sensor_realtime" else {}
                meta = dict(meta, clock=mapped)
                if not mapped:
                    meta["timeSource"] = "unknown"
                receipt = now - max(0, time.monotonic() - received)
                stamp = mapped["host_ns"] / 1e9 if mapped else receipt
                epoch = f"{p.segment}/{meta.get('session')}"
                f = Frame(d, idx, receipt, stamp, epoch, bgr, meta, mapped.get("uncertainty_ns", math.inf) / 1e9)
            else:
                pair = ctl.link.images.get(d)
                if not pair or pair[0] == self.last or not isinstance(pair[1], bytes):
                    return False
                import cv2

                self.last = pair[0]
                bgr = cv2.imdecode(np.frombuffer(pair[1], np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or max(bgr.shape[:2]) > 2048:
                    return False
                receipt = now - max(0, time.monotonic() - self.last)
                f = Frame(
                    d, self.count, receipt, receipt, p.segment, bgr, {"timeSource": "unknown", "codec": "jpeg"}
                )
        self.count += 1
        self.frame = f
        return True


class Session:
    def __init__(self, host):
        self.host, self.page = host, host.mobile
        self.ctl, self.store = host.mobile.control, host.mobile.store
        self.views = {}
        self.configs = {}
        self.ignored = set()
        self.reference = ""
        self.timeline = Timeline()
        self.engine = self.measure = None
        self.geometry_log = None
        self.cameras, self.calibration = {}, {}
        self.epoch, self.latest, self.last_result = 0, {}, None
        self.start_time = time.perf_counter()
        self.output = self.project = None
        self.take = ""
        self.armed = self.recording = self.raw = self.data = False
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="Realtime finalize")
        self.jobs = []
        self._prepared = None
        self._writers = {}
        self._receipts = {}
        self.error = self.notice = ""
        self.waiting_since = None
        self.invalid = {}
        self.origin = self.start_time
        self.saved = None
        self.last_receipt = None
        self.deadline = 0
        self.settings = dict(mode="auto", quality="balanced", device="auto")
        self.sync_options = {}
        try:
            self.configs = json.loads(host.prefs.value("mobile/configs", "{}"))
        except (ValueError, TypeError):
            self.configs = {}

    @property
    def busy(self):
        return self.armed or self.recording

    @property
    def owns_control(self):
        return bool(self.take and self.ctl.active.get("id") == self.take)

    def holds_project(self, key):
        """Scope a rename/delete guard to the actual output and its parents.

        The visible project, next destination and even the most recent take
        can all change while an earlier file is being written or transferred.
        """
        folder = PureWindowsPath(key)
        if self.busy and self.output and PureWindowsPath(self.output.name).is_relative_to(folder):
            return True
        for job, project in self._writers.items():
            if not job.done() and PureWindowsPath(project).is_relative_to(folder):
                return True
        for take, project in tuple(self._receipts.items()):
            if not PureWindowsPath(project).is_relative_to(folder):
                continue
            try:
                devices = self.store.status(take)["devices"]
                if not devices or any(slot["state"] != "published" for slot in devices.values()):
                    return True
            except (OSError, ValueError, KeyError, TypeError):
                return True
            self._receipts.pop(take, None)
        return False

    def _finalize(self, title, fn, *args, **kwargs):
        job = self.pool.submit(fn, *args, **kwargs)
        self._writers[job] = self.output.name
        self.jobs.append((title, job))

    def _destination_key(self):
        key = trial_key(self.output)
        sheet = trial_recordings.read_sheet(self.output.project_dir)
        if not sheet.trial_id or sheet.trial_id != key[2] or sheet.recordings:
            raise ValueError("试次标识或录像已改变，请核对保存位置。")
        return self.output.name, tuple(key), tuple(sheet.plan)

    def new_epoch(self):
        self.timeline = Timeline()
        self.epoch += 1
        self.latest = {}
        self.last_result = None
        self.invalid = {}
        self.waiting_since = None
        if self.engine and getattr(self.engine, "options", self.settings) != self.settings:
            self.stop_model()

    def stop_model(self):
        self.latest = {}
        self.last_result = None
        if self.engine is not None:
            self.jobs.append(("识别", self.pool.submit(self.engine.close)))
            self.engine = None

    def add(self, d, title, camera=None, *, observer=False):
        if self.busy or (self.ctl.active and not (observer and d in self.ctl.active.get("cameras", {}))):
            raise ValueError("请结束本次采集后再更改机位。")
        if any(v.device == d for v in self.views.values()):
            return
        if (
            camera
            and camera.source.isdigit()
            and any(
                v.camera and v.camera.source.isdigit() and int(v.camera.source) % 100 == int(camera.source) % 100
                for v in self.views.values()
            )
        ):
            raise ValueError("这台电脑相机已接入。")
        if len(self.views) >= 99:
            raise ValueError("当前布置最多支持 99 个机位。")
        self.ignored.discard(d)
        self.views[f"cam{len(self.views) + 1:02d}"] = View(d, title, camera)
        self.reference = self.reference or "cam01"
        self.new_epoch()
        if camera:
            camera.session_busy = lambda: self.busy or bool(self.ctl.active)
            camera.start()

    def attach(self, *args, **kw):
        camera = CameraSource(*args, **kw)
        self.add(camera.device, camera.title, camera)

    def reconnect(self, key):
        if self.busy or self.ctl.active:
            raise ValueError("请先结束本次采集，再重新连接相机。")
        view = self.views.get(key)
        if not view or not view.camera:
            raise ValueError("请重新选择本机相机。")
        view.camera.reconnect()
        self.timeline.drop(key)
        self.sync_options.pop(key, None)
        self.latest.pop(key, None)
        if self.last_result and key in self._primary_views(self.last_result):
            self.last_result = None
        view.issue = self.notice = "正在核对并重新连接相机…"

    def remove(self, name):
        if self.busy or self.ctl.active:
            raise ValueError("结束采集后才能移除机位。")
        view = self.views.pop(name)
        if view.camera:
            view.camera.close()
        self.ignored.add(view.device)
        self.views = {f"cam{i:02d}": v for i, v in enumerate(self.views.values(), 1)}
        self.reference = next(iter(self.views), "")
        self.sync_options.clear()
        self.new_epoch()

    def phone_options(self, d):
        status = self.ctl.phone(d).status
        current = self.configs.get(d)
        if current and any(all(cap[k] == current.get(k) for k in KEYS) for cap in profiles(status)):
            return current
        best = recommend([status])
        if not best:
            raise ValueError("请选择已连接且完成相机授权的手机。")
        self.configs[d] = config(best[0])
        return self.configs[d]

    def snapshot(self, analyzed=False, frames=None):
        now = time.perf_counter()
        result = {}
        for key, view in self.views.items():
            f = frames.get(key) if frames is not None else view.frame
            if not f:
                continue
            analyzed_frame, xy = self.latest.get(key, (None, {}))
            if (
                analyzed
                and self.engine
                and analyzed_frame
                and f.segment == analyzed_frame.segment
                and now - analyzed_frame.received <= 0.35
            ):
                f = analyzed_frame
            elif not analyzed_frame or f.key != analyzed_frame.key:
                xy = {}
            status = {} if view.camera else self.ctl.phone(view.device).status
            live_config = status.get("viewConfig") if status.get("state") in ("idle", "saved", "error") else None
            config = (
                dict(width=f.image.shape[1], height=f.image.shape[0], fps=view.camera.fps)
                if view.camera
                else dict(live_config or status.get("config") or {})
            )
            result[key] = dict(
                device=view.device,
                config=config,
                image=f.image,
                meta=f.meta,
                time_s=f.stamp,
                received_s=f.received,
                segment=f.segment,
                points2d=xy,
                frame=f.index,
                index=f.index,
                trusted_time=f.margin <= 0.01,
                uncertainty_s=f.uncertainty,
                stale=bool(view.issue or now - f.received > 0.6),
                moved=view.moved,
                mode="local" if view.camera else "phone",
            )
        return result

    def prepare(self, raw, data, destination=None):
        if self.busy or self.ctl.active:
            raise ValueError("仍有未结束的采集，请先核实各路状态。")
        if not (raw or data) or not self.views:
            raise ValueError("请连接相机并选择保存内容。")
        self.error = self.notice = ""
        self.raw, self.data = raw, data
        self.local, self.phones = {}, {}
        for i, view in enumerate(self.views.values(), 1):
            if view.camera:
                if raw and (problem := view.camera.spec_problem()):
                    raise ValueError(f"机位 {i}　{problem}")
                if (
                    view.issue
                    or view.camera.recovering
                    or view.camera.error
                    or not view.frame
                    or view.frame.segment != view.camera.segment
                    or time.perf_counter() - view.frame.received > 1.0
                ):
                    raise ValueError(f"请检查机位 {i} 的实时画面。")
                self.local[view.device] = i
            else:
                if not self.ctl.phone(view.device).online:
                    raise ValueError(f"机位 {i} 未连接。")
                self.phones[view.device] = i
                if raw:
                    self.phone_options(view.device)
        existing = trial_recordings.read_sheet(destination.project_dir).plan if destination else ()
        if existing and len(existing) != len(self.views):
            raise ValueError("机位数量与项目计划不同。请按原计划连接，或选择自动新建。")
        if data and any(not v.frame or time.perf_counter() - v.frame.received > 1 for v in self.views.values()):
            raise ValueError("请先取得各路监看画面，再保存运动数据。")
        names = list(existing) or [f"机位 {i}" for i in range(1, len(self.views) + 1)]
        self.output = new_measurement(names, destination)
        self._prepared = self._destination_key()
        self.take = uuid4().hex
        if self.phones and raw:
            self.ctl.prepare(self.output, self.phones, self.configs, local=self.local)
            self.take = self.ctl.active["id"]
        self.armed = True

    def begin(self):
        if not self.armed:
            return
        try:
            valid = self._prepared == self._destination_key()
        except (ValueError, OSError, TypeError, KeyError):
            valid = False
        if not valid:
            raise ValueError("准备后的保存目录、试次或机位已改变。请取消准备，核对保存位置后重新准备。")
        issues = {}
        if self.calibration and self.cameras:
            from .realtime_calibration_core import camera_issues
            issues = camera_issues(self.cameras, self.calibration, self.snapshot())
        if self.raw and not self.data and self.calibration and self.cameras:
            from .capture_store import _save
            from .paths import workspace_path
            from .realtime_records import clean
            folder = workspace_path(self.output.project_dir / "source/recording_calibration")
            folder.mkdir(exist_ok=True, parents=True)
            _save(folder / f"{self.take}.json", clean(dict(
                sources=self.source_info(), capture=self.take, calibration=self.calibration,
                trial=trial_recordings.read_sheet(self.output.project_dir).trial_id, issues=issues,
            )))
        if self.raw:
            from .capture_geometry import GeometryLog
            self.geometry_log = GeometryLog(self.output.project_dir, self.take,
                                            trial_recordings.read_sheet(self.output.project_dir).trial_id,
                                            self.snapshot(), names=self.views)
            if self.phones:
                self.ctl.start(self.output)
            else:
                self.store.begin(self.output, self.take, self.local, local=self.local)
            self._receipts[self.take] = self.output.name
        self.recording, self.armed = True, False
        self.origin = time.perf_counter()
        self.saved = self.output
        self.last_receipt = None
        self.deadline = 0
        self.notice = ""
        if self.raw:
            for view in self.views.values():
                if view.camera:
                    try:
                        view.camera.arm(self.take)
                    except Exception as exc:
                        view.issue = view.camera.error = f"未成功开录。{exc}"
                        self.error = view.title + " · " + view.issue
                        self._finalize("机位异常", self.store.event, self.take, view.device,
                                       kind="error", message=view.issue)
        if self.data:
            try:
                self.measure = MotionJournal(
                    self.output, self.take, self.source_info(), self.calibration, self.settings, self.raw,
                    issues=issues,
                )
                self.origin = self.measure.origin
            except Exception as exc:
                self.data = False
                if not self.raw:
                    self.recording = False
                raise ValueError(f"运动数据未能开始写入。请核对录像状态。{exc}") from exc
        self.epoch += 1
        self.timeline = Timeline()

    def source_info(self):
        return {
            k: dict(
                device=v.device,
                kind=("camera" if v.camera.source.isdigit() else "rtsp") if v.camera else "phone",
                config=self.configs.get(v.device, {})
                if not v.camera
                else dict(
                    fps=v.camera.fps,
                    width=v.frame.image.shape[1],
                    height=v.frame.image.shape[0],
                    manual_offset_s=self.sync_options.get(k),
                ),
            )
            for k, v in self.views.items()
        }

    def stop(self):
        if self.owns_control:
            try:
                self.ctl.stop()
            except (OSError, ValueError) as exc:
                self.error = f"请核对每部手机是否停录。{exc}"
        if self.armed:
            self.armed = False
            self.take = ""
            return
        if not self.recording:
            return
        for v in self.views.values():
            if v.camera and (clip := v.camera.detach()) is not None:
                self._finalize("电脑录像", finish_clip, clip, self.store, v.camera.error)
        if self.measure:
            self.measure.stop()
            self._finalize("运动数据", self.measure.finish)
            self.measure = None
        self.recording = False
        if self.geometry_log:
            try:
                self.geometry_log.observe(self.snapshot())
                self.geometry_log.finish()
            except (ValueError, TypeError, OSError) as exc:
                self.error = f"录像已停止，成像状态记录不完整。{exc}"
            self.geometry_log = None
        self.deadline = 0
        self.notice = f"已结束 · {self.output.name}"
        self.host.schedule_sync()

    def poll(self):
        if self.armed and self.raw and self.phones and not self.owns_control:
            self.armed = False
            self.error = "手机准备已取消，请重新准备。"
        for title, job in list(self.jobs):
            if job.done():
                self.jobs.remove((title, job))
                self._writers.pop(job, None)
                try:
                    value = job.result()
                    if title == "运动数据" and value:
                        self.error = value
                    if title == "电脑录像":
                        self.ctl.changed += 1
                        self.page.refresh_at = 0
                except Exception as exc:
                    self.error = f"{title}未完成。{exc}"
        if self.measure and self.measure.error:
            self.error = self.measure.error
        if self.raw and self.saved and not self.busy and self.take and time.monotonic() > self.deadline:
            self.deadline = time.monotonic() + 1
            if self.last_receipt is None or self.last_receipt[0] < self.last_receipt[1]:
                try:
                    record = self.store.status(self.take)
                    self.last_receipt = (
                        sum(r["state"] == "published" for r in record["devices"].values()),
                        len(record["devices"]),
                    )
                    if self.last_receipt[0] == self.last_receipt[1] and self.last_receipt[1]:
                        self._receipts.pop(self.take, None)
                    if record.get("error"):
                        self.error = record["error"]
                except (ValueError, OSError) as exc:
                    self.error = str(exc)

    def observe(self, enabled):
        now = time.perf_counter()
        for name, v in self.views.items():
            generation = self.timeline.generation
            previous = v.frame
            old_issue = v.issue
            if v.accept(self.ctl, now):
                f = v.frame
                if v.camera and v.camera.recovery_note and (not previous or f.segment != previous.segment):
                    self.sync_options.pop(name, None)
                    self.notice = name + " · " + v.camera.recovery_note
                if v.camera and name in self.sync_options:
                    f = Frame(
                        f.device,
                        f.index,
                        f.received,
                        f.received - self.sync_options[name],
                        f.segment,
                        f.image,
                        dict(f.meta, manual_offset_s=self.sync_options[name]),
                    )
                    v.frame = f
                self.timeline.add(name, f)
            if v.issue:
                self.timeline.drop(name)
                if v.camera:
                    self.sync_options.pop(name, None)
                    if v.camera.error and old_issue != v.issue and not self.busy:
                        self.notice = name + " · " + v.camera.error
                    if self.measure and old_issue != v.issue:
                        self.measure.interruptions.append(
                            dict(time_s=now - self.measure.origin, camera=name, reason=v.issue)
                        )
            if generation != self.timeline.generation:
                self.latest.pop(name, None)
                if self.last_result and name in self._primary_views(self.last_result):
                    self.last_result = None
        if getattr(self, "geometry_log", None) and self.recording:
            self.geometry_log.observe(self.snapshot())
        if not enabled or not self.views:
            if self.engine:
                self.stop_model()
            return
        if not self.engine:
            self.engine = Inference(**self.settings)
        response = self.engine.poll()
        finished = None
        if response:
            frames, (epoch, revisions), result = response
            stale = {k for k in frames if revisions.get(k) != self.timeline.revisions.get(k)}
            used = self._primary_views(result)
            if epoch == self.epoch:
                # A pending detector may finish after a different camera reopens.
                # Retain the valid primary sample, excluding only obsolete images.
                for key in stale:
                    frames.pop(key)
                    for field in ("points2d", "scores", "metrics2d"):
                        result.get(field, {}).pop(key, None)
                    result.get("quality", {}).get("views", {}).pop(key, None)
                if stale.intersection(used):
                    # The solver used an obsolete observation. The independent
                    # projections of the other cameras still have valid evidence.
                    result.update(
                        primary_updated=False,
                        time_s=None,
                        space="2d",
                        metrics={},
                        raw3d={},
                        points3d={},
                        com=None,
                        status="机位二维",
                    )
                    result["quality"].update(
                        group=[],
                        points={},
                        segment_changed=False,
                        metric_scale=False,
                        vertical=False,
                        time_trusted=None,
                        skew_ms=None,
                        reprojection_px=None,
                        reasons=["机位时间段已改变"],
                    )
                    result["quality"].pop("com", None)
                if result.get("space") == "3d" and any(
                    "manual_offset_s" in frames[k].meta for k in used if k in frames
                ):
                    result["status"] += " · 人工核对主机收帧时间"
                for key, f in frames.items():
                    self.latest[key] = f, result["points2d"].get(key, {})
                if result.get("primary_updated", True):
                    self.last_result = result
                if self.measure and frames:
                    self.measure.add(result, frames, self.reference, self.calibration.get("version"))
                if frames:
                    finished = frames, result
        if not self.engine.ready or self.engine.pending:
            return finished
        eligible = {}
        if self.cameras and self.settings["mode"] == "auto":
            from .realtime_calibration_core import camera_issues

            self.invalid = camera_issues(self.cameras, self.calibration, self.snapshot())
            eligible = {k: c for k, c in self.cameras.items() if k not in self.invalid}
            # At most one short wait for the other camera. Monitoring never waits.
            available = [
                k
                for k in eligible
                if self.timeline.buffers.get(k)
                and self.timeline.buffers[k][-1].index > self.timeline.used.get(k, -1)
            ]
            if len(available) == 1 and len(eligible) > 1:
                self.waiting_since = self.waiting_since or now
                if now - self.waiting_since < 0.018:
                    return finished
        self.waiting_since = None
        frames, matched = self.timeline.select(now, eligible, self.reference)
        if frames:
            if matched:
                invalid = camera_issues(
                    {k: eligible[k] for k in matched}, self.calibration, self.snapshot(frames=frames)
                )
                self.invalid.update(invalid)
                matched.difference_update(invalid)
            self.engine.submit(
                frames,
                {k: eligible[k] for k in matched},
                self.reference,
                bool(self.calibration.get("scale")),
                (self.epoch, self.timeline.revisions.copy()),
                bool(self.calibration.get("vertical")),
            )
        return finished

    def _primary_views(self, result):
        if not result.get("primary_updated", True):
            return ()
        if result.get("space") == "3d":
            return result["quality"]["group"]
        return (self.reference,)

    def release(self):
        if self.busy:
            return
        for view in self.views.values():
            if view.camera:
                view.camera.close()
        self.views.clear()
        self.ignored.clear()
        self.reference = ""
        self.cameras, self.calibration = {}, {}
        self.sync_options.clear()
        self.stop_model()
        self.new_epoch()

    def shutdown(self):
        self.release()
        self.pool.shutdown(wait=False)

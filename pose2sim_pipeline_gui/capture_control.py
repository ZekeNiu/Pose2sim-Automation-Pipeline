"""One active group of phones. A disconnected member never implies a stop."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from queue import Empty
from statistics import median
import math
import time
from uuid import uuid4

from . import paths, project_locations, trial_group, trial_recordings
from .capture_link import Link, atomic_json
from .capture_hotspot import Hotspot


class Clock:
    """Four timestamps in nanoseconds. Offset is device minus host."""
    def __init__(self):
        self.samples = deque(maxlen=384)

    def add(self, t0, t1, t2, t3):
        if not all(type(t) is int and 0 < t < 2**63 for t in (t0, t1, t2, t3)):
            return
        rtt = (t3 - t0) - (t2 - t1)
        if not 0 <= rtt < 500_000_000 or t2 < t1 or t3 - t0 > 1_000_000_000:
            return
        # A delayed or duplicated echo must not bootstrap a clock estimate.
        if self.samples and (t0 <= self.samples[-1][2] or t3 <= self.samples[-1][-1]):
            return
        delta = ((t1 - t0) + (t2 - t3)) // 2
        if self.samples and (t3 - self.samples[-1][-1] > 5_000_000_000
                             or abs(delta - self.samples[-1][1]) > max(rtt, self.samples[-1][0]) + 15_000_000):
            self.samples.clear()
        self.samples.append((rtt, delta, t0, t1, t2, t3))

    def estimate(self, now):
        values = [s for s in self.samples if 0 <= now - s[-1] <= 5_000_000_000]
        if len(values) < 3:
            return {}
        best = sorted(values)[:3]
        # In each time bin the lowest RTT is least vulnerable to queueing. Estimate a
        # rate only after enough elapsed time; unstable slopes remain explicitly unknown.
        bins = {}
        for sample in self.samples:
            if 0 <= now - sample[-1] <= 120_000_000_000:
                key = (now - sample[-1]) // 5_000_000_000
                if sample[0] < 20_000_000 and (key not in bins or sample[0] < bins[key][0]):
                    bins[key] = sample
        trend = None
        scatter = 0.
        if len(bins) >= 5:
            slopes = [(a[1]-b[1]) / (a[-1]-b[-1]) for a in bins.values() for b in bins.values()
                      if a[-1] - b[-1] >= 15_000_000_000]
            if len(slopes) >= 3:
                fit = median(slopes)
                spread = median(abs(s-fit) for s in slopes)
                if abs(fit) <= .001 and spread <= .0001:
                    trend = fit
                    scatter = spread
        ages = [now - (v[2] + v[-1]) // 2 for v in best]
        offsets = [v[1] + round(age * (trend or 0)) for v, age in zip(best, ages)]
        offset = median(offsets)
        return dict(offset=offset, rtt=best[0][0],
                    anchor_ns=now, drift_ppm=None if trend is None else trend*1e6, mapping_version=2,
                    uncertainty=max(abs(delta - offset) + (v[0]+1)//2 + math.ceil(scatter*age)
                                    for v, age, delta in zip(best, ages, offsets)),
                    samples=[v[2:] for v in values])


def start_schedule(now, estimates):
    """One future host instant, projected into each phone's monotonic clock."""
    from .capture_media import valid_clock
    target = now + 650_000_000
    ticks = {}
    for device, clock in estimates.items():
        if (not valid_clock(clock, now) or clock["uncertainty"] >= 100_000_000
                or clock.get("anchor_ns", now) != now):
            break
        drift = round((target - now) * (clock.get("drift_ppm") or 0) * 1e-6)
        tick = target + clock["offset"] + drift
        if not 0 < tick < 2**63:
            break
        ticks[device] = tick
    if not ticks or len(ticks) != len(estimates):
        return 0, dict.fromkeys(estimates, 0)
    return target, ticks


KEYS = ("lens", "width", "height", "fps")
END = {"saved", "error", "manual"}
STATES = {"idle", "preparing", "ready", "starting", "recording", "stopping", "saved", "error"}


def profiles(status):
    caps = status.get("caps", [])
    return [c for c in caps if isinstance(c, dict) and isinstance(c.get("lens"), str)
            and all(type(c.get(k)) is int and 0 < c[k] <= 16384 for k in KEYS[1:])] if isinstance(caps, list) else []


def recommend(phones):
    """Seek shared modes without forcing all cameras down to a slow or tiny stream."""
    groups = []
    for phone in phones:
        caps = profiles(phone)
        rear = [c for c in caps if any(tag in str(c.get("name")) for tag in ("后置", "主摄"))]
        caps = rear or caps
        # These are recommendation preferences only. Manual mode selection always
        # retains the full phone report, including rates outside these targets.
        regular = [c for c in caps if c["fps"] >= 24]
        usable = [c for c in regular if min(c["width"], c["height"]) >= 720]
        pool = usable or regular or caps
        standard = [c for c in pool if 30 <= c["fps"] <= 60]
        pool = standard or pool
        main = next((c["lens"] for c in pool if "主摄" in str(c.get("name"))), None)
        groups.append([c for c in pool if c["lens"] == main] if main is not None else pool)
    if not groups or not all(groups):
        return []
    def mode(c):
        return tuple(c[k] for k in KEYS[1:])
    shared = set.intersection(*(set(map(mode, g)) for g in groups))
    rates = set.intersection(*({c["fps"] for c in g} for g in groups))

    def score(c):
        return (mode(c) not in shared, c["fps"] not in rates, abs(c["fps"] - 60),
                abs(c["height"] - 1080), abs(c["width"] - 1920))
    return [min(group, key=score) for group in groups]


def config(cap):
    return {**{k: cap[k] for k in KEYS},
            "lockFocus": cap.get("lockFocus") is True, "lockExposure": cap.get("lockExposure") is True,
            "stabilize": False, "audio": False}


def camera_busy(status):
    if status.get("cameraOpening") is True:
        return "相机正在打开，请稍候"
    if status.get("paused") is True:
        if status.get("previewFailed") is True:
            return "取景失败，请检查相机后点「••• → 恢复相机」"
        return "相机已暂停，请点「••• → 恢复相机」"
    return ""


def seeking(status):
    return status.get("focusState") == "seeking" or status.get("config", {}).get("focusState") == "seeking"


@dataclass
class Phone:
    online: bool = False
    status: dict = field(default_factory=dict)
    clock: Clock = field(default_factory=Clock)
    segment: str = field(default_factory=lambda: uuid4().hex)
    last: float = 0
    note: str = ""
    sent_stop: float = 0
    last_sample: int = 0


def trial_key(w):
    info = trial_group.info(w)
    return [project_locations._identity(w.project_dir), info.group_id, info.trial_id, info.revision]


class Coordinator:
    """Called from the UI timer. Socket I/O, hashing and event archiving run off the GUI thread."""
    def __init__(self, store, link=None):
        self.store = store
        self.link = link or Link(store)
        self.hotspot = Hotspot()
        self.file = paths.workspace_path(paths.WORKSPACE_ROOT / ".lab/mobile-session.json")
        self.phones = {}
        self.active = {}
        self.preview = False
        self.warning = ""
        self.changed = 0
        self.archive = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Capture events")
        if self.file.is_file():
            self.active = json.loads(self.file.read_text(encoding="utf-8"))
            if not isinstance(self.active, dict) or (self.active and (
                    not {"id", "started", "project", "key", "cameras", "terminal", "recorded", "stop",
                         "configs", "plan"}.issubset(self.active) or not isinstance(self.active["cameras"], dict))):
                raise ValueError("采集会话文件不完整。请在手机上核实停录并保留原片。")
            if self.active:
                self.warning = "上次采集尚未结束，请连接原手机核对。"

    def phone(self, d):
        return self.phones.setdefault(d, Phone())

    @property
    def started(self):
        return bool(self.active.get("started"))

    def current(self, w):
        return bool(self.active and w and trial_key(w) == self.active["key"])

    def _save(self):
        atomic_json(self.file, self.active)

    def _event(self, d, kind, **details):
        capture = self.active["id"]
        stamp = time.perf_counter_ns()

        def write():
            try:
                self.store.event(capture, d, host_ns=stamp, kind=kind, **details)
            except (ValueError, OSError, KeyError) as exc:
                self.link.events.put(("warning", d, f"时间记录未保存。{exc}"))
        self.archive.submit(write)

    def _check_target(self, w, cameras):
        sheet = trial_recordings.read_sheet(w.project_dir)
        if (not sheet.plan or not sheet.trial_id or sorted(cameras.values()) != list(range(1, len(sheet.plan) + 1))
                or len(set(cameras)) != len(sheet.plan)):
            raise ValueError("请为每个机位分配一台不同的手机。")
        if (w.status().is_batch or sheet.recordings or trial_recordings.protected(w, sheet)
                or trial_recordings.inspect_sheet(w.project_dir, sheet) != trial_recordings.assess(sheet)):
            raise ValueError("已有录像、结果或未登记文件，请新建项目再拍摄。")
        if self.store.list_for(w):
            raise ValueError("该项目已有一次采集记录，请点「拍下一次」。")
        return sheet

    def prepare(self, w, cameras, configs, *, local=None):
        if self.active:
            raise ValueError("请先结束上一次采集。")
        local = dict(local or {})
        if cameras.keys() & local.keys():
            raise ValueError("手机和电脑机位的设备编号重复。")
        sheet = self._check_target(w, {**cameras, **local})
        for d, n in cameras.items():
            p = self.phone(d)
            if not p.online or p.status.get("state") not in ("idle", "saved", "error", "ready"):
                raise ValueError(f"{sheet.plan[n-1]}尚未连接或正在使用，请检查手机。")
            if problem := camera_busy(p.status):
                raise ValueError(f"{sheet.plan[n-1]}　{problem}")
            if not any(all(c[k] == configs[d].get(k) for k in KEYS) for c in profiles(p.status)):
                raise ValueError(f"{sheet.plan[n-1]}不支持所选参数，请重新选择。")
        self.active = dict(id=uuid4().hex, project=w.name, key=trial_key(w), plan=list(sheet.plan),
                           cameras=dict(cameras), local=local, configs={d: dict(configs[d]) for d in cameras},
                           started=False, stop=False, terminal={}, recorded=[])
        self._save()
        self.warning = ""
        for d in cameras:
            self.phone(d).note = ""
            self.link.send(d, type="prepare", capture=self.active["id"], config=configs[d])

    def can_resume(self, d):
        p = self.phone(d)
        return (not self.active and p.online and p.status.get("paused") is True
                and p.status.get("cameraOpening") is not True and p.status.get("state") in ("idle", "saved", "error"))

    def map_frame(self, d, sensor_ns):
        """Map a verified REALTIME timestamp in the current connection; omit stale mappings."""
        p = self.phone(d)
        if not p.online or type(sensor_ns) not in (int, float) or not math.isfinite(sensor_ns):
            return {}
        now = time.perf_counter_ns()
        clock = p.clock.estimate(now)
        if not clock:
            return {}
        seconds = (sensor_ns - now - clock["offset"]) / 1e9
        if not -5 <= seconds <= .5:
            return {}
        rate = 1 + (clock["drift_ppm"] or 0) * 1e-6
        host = now + round((sensor_ns - now - clock["offset"]) / rate)
        offset = int(sensor_ns) - host
        return dict(host_ns=int(sensor_ns)-offset, offset_ns=offset, drift_ppm=clock["drift_ppm"],
                    uncertainty_ns=clock["uncertainty"], segment=p.segment, rtt_ns=clock["rtt"])

    def _remote(self, d):
        p = self.phone(d)
        if not p.online:
            raise ValueError("手机离线，请重新连接后操作。")
        if p.status.get("remote") is not True:
            raise ValueError("当前手机端不支持远程调节，请在手机上操作或升级。")
        return p.status

    def focus(self, d, x=.5, y=.5, lock=False, auto=False, session=None, displayed=None):
        status = self._remote(d)
        current = getattr(self.link, "frames", {}).get(d)
        if status.get("state") not in ("idle", "ready", "saved", "error") or camera_busy(status):
            raise ValueError("请在待机或准备就绪时对焦。")
        if not current or time.monotonic() - current[0] > .8:
            raise ValueError("没有最近的预览，请恢复画面后再点按。")
        meta = current[-1]
        if (session is not None and session != meta["session"]) or (displayed is not None and any(
                displayed.get(k) != meta.get(k) for k in ("rotation", "mirror", "source", "width", "height",
                                                         "crop", "physicalLens", "zoomRatio"))):
            raise ValueError("取景已改变，请重新点按。")
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("请点按画面内的位置。")
        self.link.send(d, type="focus", session=meta["session"], rotation=meta["rotation"],
                       x=float(1-x if meta.get("mirror") else x), y=float(y), lock=bool(lock),
                       auto=bool(auto), crop=meta.get("crop"), lens=meta.get("physicalLens"),
                       source=bool(meta.get("source")))

    def camera(self, d, **options):
        status = self._remote(d)
        if not options:
            raise ValueError("请先选择相机操作。")
        if not set(options) <= {"dim", "hidden"} and (
                d in self.active.get("cameras", {}) or status.get("state") not in ("idle", "saved", "error")):
            raise ValueError("准备或录像中只能隐藏画面或调暗屏幕。")
        if not set(options) <= {"dim", "hidden", "pause"}:
            if not any(all(c[k] == options.get(k) for k in KEYS) for c in profiles(status)):
                raise ValueError("相机不支持该镜头或录像规格。")
        self.link.send(d, type="camera", options=options)

    def resume_camera(self, d):
        if not self.can_resume(d):
            return
        self.link.images.pop(d, None)
        self.link.send(d, type="resumeCamera")

    def readiness_issue(self, d):
        p = self.phone(d)
        status = p.status
        if not p.online:
            return "手机离线，请检查连接"
        if status.get("paused") is True:
            return "相机已暂停，请取消准备后恢复相机"
        if status.get("cameraOpening") is True:
            return "相机正在打开，请稍候"
        if d not in self.active.get("cameras", {}) or status.get("capture") != self.active["id"]:
            return "等待手机确认本次准备"
        if seeking(status):
            return "正在对焦，请保持手机稳定。若未合焦，请在手机上重新点按"
        if status.get("state") != "ready":
            return "等待手机就绪"
        actual = status.get("config", {})
        requested = self.active["configs"][d]
        if not all(actual.get(k) == requested[k] for k in KEYS):
            return "参数不符，请取消准备并重新选择"
        if requested.get("codec", "avc") != actual.get("codec", "avc"):
            return "录像编码与请求不符，请取消准备并重新选择"
        missing = [title for k, title in (("lockFocus", "对焦"), ("lockExposure", "曝光"),
                                          ("lockWhiteBalance", "白平衡"))
                   if requested.get(k) and actual.get(k) is not True]
        if missing:
            return "未确认锁定" + "和".join(missing) + "，请取消准备后重试或调整录像参数"
        return ""

    def ready(self, d):
        return not self.readiness_issue(d)

    def start(self, w):
        a = self.active
        if not a or self.started or not self.current(w):
            raise ValueError("请先确认每台手机已按所选参数准备完毕。")
        for d, n in a["cameras"].items():
            if problem := self.readiness_issue(d):
                raise ValueError(f"{a['plan'][n-1]}　{problem}")
        local = a.get("local", {})
        all_devices = {**a["cameras"], **local}
        sheet = self._check_target(w, all_devices)
        if list(sheet.plan) != a["plan"]:
            raise ValueError("机位已变更，请重新准备。")
        peers = self.link.devices()
        self.store.begin(w, a["id"], all_devices, configs=a["configs"],
                         phones={d: peers[d] for d in a["cameras"]}, **({"local": local} if local else {}))
        a["started"] = True
        a["utc_ns"] = time.time_ns()
        self._save()
        now = time.perf_counter_ns()
        estimates = {d: self.phone(d).clock.estimate(now) for d in a["cameras"]}
        target, ticks = start_schedule(now, estimates)
        for d, clock in estimates.items():
            when = ticks[d]
            self._event(d, "start", clock=clock, segment=self.phone(d).segment, target=target, atNs=when)
            self.link.send(d, type="start", capture=a["id"], atNs=when)

    def preview_enabled(self, enabled):
        if self.preview != enabled:
            self.preview = enabled
            for d, phone in self.phones.items():
                if phone.online:
                    self.link.send(d, type="preview", enabled=enabled)
            if not enabled:
                self.link.images.clear()
                getattr(self.link, "frames", {}).clear()

    def _send_stop(self, d):
        p = self.phone(d)
        p.sent_stop = time.monotonic()
        self._event(d, "stop", online=p.online, segment=p.segment, clock=p.clock.estimate(time.perf_counter_ns()))
        self.link.send(d, type="stop", capture=self.active["id"], atNs=0)

    def stop(self):
        if not self.active:
            return
        a = self.active
        if not self.started:
            for d in a["cameras"]:
                self.link.send(d, type="cancel", capture=a["id"], atNs=0)
            self.active = {}
            self._save()
            return
        a["stop"] = True
        try:
            self._save()
        finally:
            for d in a["cameras"]:
                if d not in a["terminal"]:
                    self._send_stop(d)

    def needs_confirmation(self, d):
        a = self.active
        p = self.phone(d)
        return (self.started and a["stop"] and d in a["cameras"] and d not in a["terminal"]
                and (not p.online or (p.status.get("capture") != a["id"]
                     and p.status.get("state") not in ("recording", "starting", "stopping"))))

    def manual(self, d, capture):
        """Operator verified stop at the phone. Never infer media availability."""
        if self.needs_confirmation(d) and self.active["id"] == capture:
            self._event(d, "manual", message="操作者已在手机确认停止，尚待核对原片。")
            self._terminal(d, "manual")

    def _terminal(self, d, state):
        self.active["terminal"][d] = state
        if len(self.active["terminal"]) == len(self.active["cameras"]):
            self.active = {}
            self.changed += 1
        self._save()

    def _status(self, d, msg):
        p = self.phone(d)
        state = msg.get("state")
        if not isinstance(state, str) or state not in STATES or not isinstance(msg.get("config", {}), dict):
            return
        previous = p.status
        if camera_busy(msg) or camera_busy(previous):
            self.link.images.pop(d, None)
            getattr(self.link, "frames", {}).pop(d, None)
        for k in ("caps", "controls"):
            if k not in msg and k in previous:
                msg[k] = previous[k]
        p.status = msg
        p.last = time.monotonic()
        p.online = True
        a = self.active
        if not self.started or d not in a["cameras"] or d in a["terminal"] or msg.get("capture") != a["id"]:
            return
        now = msg["_host"]
        if state == "recording" and d not in a["recorded"]:
            a["recorded"].append(d)
            self._save()
        if state != previous.get("state") or previous.get("capture") != a["id"] or state in END:
            self._event(d, state, segment=p.segment, clock=p.clock.estimate(now),
                        early=state in END and not a["stop"], **{k: msg.get(k) for k in
                           ("message", "config", "frames", "firstNs", "lastNs", "prepareRxNs", "startRxNs", "stopRxNs")})
        if state in END:
            self._terminal(d, state)
        elif a["stop"] and p.last - p.sent_stop > 2:
            self._send_stop(d)
        elif now - p.last_sample > 3_000_000_000:
            self._event(d, "clock", clock=p.clock.estimate(now), segment=p.segment)
            p.last_sample = now

    def poll(self):
        for _ in range(200):
            try:
                kind, d, msg = self.link.events.get_nowait()
            except Empty:
                break
            p = self.phone(d) if d else None
            if kind == "status":
                self._status(d, msg)
            elif kind == "pong":
                samples = p.clock.samples
                was = len(samples)
                p.clock.add(msg.get("t0"), msg.get("t1"), msg.get("t2"), msg["_host"])
                if was and len(samples) == 1:
                    p.segment = uuid4().hex
            elif kind in ("online", "offline"):
                p.online = False
                p.status = {}
                p.clock = Clock()
                p.segment = uuid4().hex
                if kind == "online":
                    p.note = ""
                    # The old connection could not acknowledge STOP. Retry on
                    # the first matching recording status from the new one.
                    p.sent_stop = 0
                    self.link.send(d, type="preview", enabled=self.preview)
                if self.started and d in self.active["cameras"]:
                    self._event(d, kind, segment=p.segment)
            elif kind == "warning":
                if d:
                    p.note = msg
                self.warning = msg
            elif kind == "received":
                p.note = ""
                self.changed += 1
        for d, p in self.phones.items():
            if p.online and time.monotonic() - p.last > 4:
                p.online = False
            if not p.online or camera_busy(p.status):
                self.link.images.pop(d, None)
                getattr(self.link, "frames", {}).pop(d, None)

    def shutdown(self):
        if self.active and not self.started:
            self.stop()
        self.link.close()
        self.hotspot.close()
        self.archive.shutdown(wait=False)

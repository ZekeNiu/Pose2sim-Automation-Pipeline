"""Evidence from the phone clock and an independent visual test, never host frame arrival."""
from __future__ import annotations

from datetime import datetime
import time
import itertools

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout, QLineEdit

from .lab_ui import box, btn, label, note, prompt
from .capture_optics import lock_warning, optics_lines


def estimate(slot, key):
    from .capture_media import valid_clock
    meta = slot["meta"]
    if not slot.get("media", {}).get("clock_verified") or meta.get("timeSource") != "sensor_realtime":
        return None
    tick = meta.get(key)
    if type(tick) is not int or tick <= 0:
        return None
    events = slot["events"]
    # Never extrapolate through a disconnection, clock reset or an unobserved stop.
    edge = "start" if key == "firstNs" else "saved"
    refs = [e for e in events if e.get("kind") == edge]
    if not refs:
        return None
    ref = refs[-1]
    segment = ref.get("segment")
    if key == "lastNs" and not any(e.get("kind") == "recording" and e.get("segment") == segment for e in events):
        return None
    candidates = []
    for e in events:
        c = e.get("clock")
        if not segment or e.get("segment") != segment or not c:
            continue
        if not valid_clock(c, e.get("host_ns")):
            continue
        host = tick - c["offset"]
        if c.get("drift_ppm") and c.get("anchor_ns"):
            anchor = c["anchor_ns"]
            host = anchor + round((host-anchor) / (1 + c["drift_ppm"] * 1e-6))
        distance = max(abs(host-e["host_ns"]), abs(host-c.get("anchor_ns", e["host_ns"])))
        if distance <= 5_000_000_000:
            candidates.append((distance, host, c["uncertainty"]))
    return min(candidates)[1:] if candidates else None


def shared_intervals(devices):
    """Intersection of time coverage only. Never treat it as independently verified matching."""
    runs = [d.get("media", {}).get("mapped_intervals", []) for d in devices]
    if len(runs) < 2 or not all(runs):
        return []
    # Advance all lists that end at this boundary. Do not interpolate over gaps.
    iterators = list(map(iter, runs))
    current = [next(i) for i in iterators]
    shared = []
    while all(current):
        start = max(row["start_ns"] for row in current)
        end = min(row["end_ns"] for row in current)
        if end >= start:
            shared.append((start, end, sum(sorted((row["max_uncertainty_ns"] for row in current),
                                                  reverse=True)[:2])))
        for i, row in enumerate(current):
            if row["end_ns"] == end:
                current[i] = next(iterators[i], None)
    return shared


def timing_report(data):
    devices = data["devices"]
    rows = sorted(data["cameras"].items(), key=lambda t: t[1])
    out = [datetime.fromtimestamp(data["created_ns"] / 1e9).strftime("%Y-%m-%d %H:%M:%S"),
           f"拍摄编号  {data['capture']}"]
    relative = {d: [] for d, _ in rows}
    for key, name in (("firstNs", "首帧"), ("lastNs", "末帧")):
        values = [estimate(devices[d], key) for d, _ in rows]
        if len(rows) >= 2 and all(values):
            ticks, err = zip(*values)
            for (d, _), (stamp, uncertainty) in zip(rows, values):
                relative[d].append(f"{name}比最早机位晚 {(stamp-min(ticks))/1e6:.2f} ms"
                                   f"　校时不确定度 {uncertainty/1e6:.2f} ms")
            out.append(f"{name}时差估计  {(max(ticks) - min(ticks))/1e6:.2f} ms"
                       f"    两路校时不确定度之和最高 {sum(sorted(err)[-2:])/1e6:.2f} ms")
        else:
            out.append(f"{name}时差  缺少可比较的时间记录")
    out.append("时差取各机位的极差。校时不确定度由网络往返及偏移波动估计，未计入传感器误差。")
    out.append("画面对齐与实际曝光同步需独立验证。")
    if len(rows) > 1 and any("host_mapped" in devices[d]["media"] for d, _ in rows):
        intervals = shared_intervals([devices[d] for d, _ in rows])
        if intervals:
            start = intervals[0][0]
            out.append("共同时间记录区间（以首次交集为零点，逐帧能否融合还需检查时差和空间标定）")
            for a, b, uncertainty in itertools.islice(intervals, 10):
                out.append(f"  {(a-start)/1e9:.3f}–{(b-start)/1e9:.3f} 秒　两路校时不确定度估计之和最高 "
                           f"{uncertainty/1e6:.2f} ms")
            if len(intervals) > 10 or any(devices[d]["media"].get("interval_count", 0) > 256 for d, _ in rows):
                out.append("仅列出部分区间，完整时间请核对逐帧记录。")
        else:
            out.append("各机位尚无可比较的共同传感器时间记录。")
    for d, n in rows:
        slot = devices[d]
        phone = data["data"].get("phones", {}).get(d, {})
        if not isinstance(phone, dict):
            phone = {"name": str(phone)}
        name = phone.get("name") or phone.get("model") or d[:8]
        out.extend(["", f"{data['plan'][n-1]}　{name}　{phone.get('os','')}　{d[:8]}"])
        out.extend(relative[d])
        config = data["data"].get("configs", {}).get(d, {})
        if config and all(k in config for k in ("width", "height", "fps", "lens")):
            out.append(f"请求  {config['width']} × {config['height']}  ·  {config['fps']} 帧/秒　镜头 {config['lens']}")
        media = slot["media"]
        if media:
            fps = media.get("fps")
            rate = f"{fps:.2f} 帧/秒" if fps else "帧率未知"
            out.append(f"原片  {media.get('width')} × {media.get('height')}  ·  {rate}　{media.get('frames')} 帧")
            if media.get("timeSource") == "host_receive":
                out.append("电脑相机只记录主机收帧时刻，实际曝光时间未知。")
            elif "sensor_matches" in media:
                out.append(f"传感器时间唯一对应 {media['sensor_matches']}/{media['frames']} 帧"
                           f"　可定位到电脑时间 {media['host_mapped']} 帧")
            out.extend(str(s) for s in media.get("warnings", []))
        out.append(slot["message"] or "待核对")
        meta = slot["meta"]
        actual = meta.get("config", {})
        if config and actual:
            for key, title in (("iso", "ISO"), ("exposureNs", "曝光时间（ns）"), ("ev", "曝光补偿档数"),
                               ("zoom", "变焦倍数"), ("awb", "白平衡模式"), ("rotation", "方向（度）"),
                               ("codec", "编码"), ("lockWhiteBalance", "锁定白平衡")):
                if key in config:
                    requested = config[key]
                    measured = actual.get(key)
                    if key == "lockWhiteBalance":
                        requested = "是" if requested else "否"
                        if measured is not None:
                            measured = "是" if measured else "否"
                    out.append(f"{title}  设置 {requested}　设备回报 {measured if measured is not None else '未知'}")
        if warning := lock_warning(meta.get("config")):
            out.append(warning)
        out.extend(optics_lines(meta.get("config")))
        if meta.get("reason"):
            out.append(str(meta["reason"]))
        for ev in slot["events"]:
            k = ev.get("kind")
            if k == "visual":
                out.append(f"共同画面时码　{ev['first_ms']} 至 {ev['last_ms']} ms　"
                           f"各机位首帧差 {ev['spread_ms'][0]} ms，末帧差 {ev['spread_ms'][1]} ms（屏幕读数）")
            elif k == "start":
                out.append("预约开始" if ev.get("target") else "立即开始，校时样本不足")
            elif k == "offline":
                out.append("录制期间连接中断")
            elif k == "manual":
                out.append(ev["message"])
            elif k in ("error", "saved"):
                out.append(("未正常录制" if k == "error" else "提前停止" if ev.get("early") else "手机已保存")
                           + "　" + str(ev.get("message") or ""))
    return "\n".join(out)


class Target(QDialog):
    """A common visual counter. Its actual refresh, not the timer interval, limits resolution."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("共同画面时码")
        self.resize(670, 300)
        self.counter = label("")
        self.counter.setAlignment(Qt.AlignCenter)
        self.counter.setStyleSheet("background:#181816;color:white;font: bold 82px Consolas;")
        self.counter.setMinimumWidth(560)
        self.info = note("让所有机位看清同一屏幕。记录首帧和末帧读数，并在中段另留画面核对。")
        layout = QVBoxLayout(self)
        layout.addWidget(self.counter, 1)
        layout.addWidget(self.info)
        self.start = time.perf_counter_ns()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(5)
        self.setAttribute(Qt.WA_DeleteOnClose)

    def tick(self):
        elapsed = (time.perf_counter_ns() - self.start) // 1_000_000
        self.counter.setText(f"{elapsed:08d} ms")
        if self.windowHandle():
            rate = self.windowHandle().screen().refreshRate()
            text = (f"让所有机位看清同一屏幕，记录首末帧读数。显示器报告 {rate:.1f} Hz。"
                    "读数单位为毫秒，实际分辨率受屏幕刷新和拍摄帧率限制。")
            if self.info.text() != text:
                self.info.setText(text)


def visual_check(parent, record, save):
    dialog, layout = prompt(parent, "独立画面核对", 540)
    layout.addWidget(note("仅用于各机位都拍到了同一连续时码的试录。按原片首末可解码帧填写读数，"
                          "看不清时不要估填。保留未参与校时的中段事件，另行核对漂移。"))
    fields = {}
    layout.addWidget(box((label("机位"), 1), (label("首帧 / ms"), 1), (label("末帧 / ms"), 1)))
    for d, n in sorted(record["cameras"].items(), key=lambda pair: pair[1]):
        a, b = QLineEdit(), QLineEdit()
        fields[d] = a, b
        layout.addWidget(box((label(record["plan"][n-1]), 1), (a, 1), (b, 1)))
    issue = note("")
    layout.addWidget(issue)

    def accept():
        try:
            values = {d: [int(item.text()) for item in pair] for d, pair in fields.items()}
            if len(values) < 2 or not all(0 <= i < j <= 10**10 for i, j in values.values()):
                raise ValueError
            result = [max(col) - min(col) for col in zip(*values.values())]
            save(values, result)
            dialog.accept()
        except ValueError:
            issue.setText("至少需要两路可读的整数时码。末帧读数应大于首帧。")
    layout.addWidget(box(None, btn("取消", dialog.reject), btn("保存核对结果", accept, primary=True)))
    return dialog.exec()

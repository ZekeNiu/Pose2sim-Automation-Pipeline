"""Compact capture summary. A start command is not an exposure timestamp."""
from __future__ import annotations

from datetime import datetime

from .capture_timing import estimate, shared_intervals
from .timing_report import _note, _number, _source, _table, _title


def _positive(v):
    return type(v) is int and 0 < v < 2**63


def start_details(slot, local=False):
    meta, media = slot.get("meta") or {}, slot.get("media") or {}
    if local or meta.get("timeSource") == "host_receive":
        return "本机", None, None, ""
    starts = [e for e in slot.get("events", []) if e.get("kind") == "start"]
    if len(starts) != 1:
        return "待核对", None, None, "缺少唯一的开始指令记录"
    event = starts[0]
    planned = event.get("atNs")
    if planned == 0 and not event.get("target"):
        return "立即", None, None, ""
    if not _positive(planned) or not _positive(event.get("target")):
        return "待核对", None, None, "预约时间记录不完整"
    lead = first = None
    notes = []
    received = meta.get("startRxNs")
    if _positive(received):
        lead = (planned-received)/1e6
        if lead < 0:
            notes.append("设备收到指令时已过预约时间")
    else:
        notes.append("缺少设备收令时间")
    if not _positive(meta.get("targetNs")) or meta["targetNs"] != planned:
        notes.append("设备回报的预约时间未能与指令匹配")
    elif (meta.get("timeSource") == "sensor_realtime" and media.get("clock_verified") is True
          and _positive(meta.get("firstNs"))):
        first = (meta["firstNs"]-planned)/1e6
        if first < 0:
            notes.append("首帧早于预约时间，请复核原片")
    else:
        notes.append("缺少可核实的首帧传感器时间")
    return "预约", lead, first, "，".join(notes)


def capture_summary(data):
    slots = data["devices"]
    order = sorted(data["cameras"].items(), key=lambda item: item[1])
    ready = sum(slots[d].get("state") == "published" for d, _ in order)
    stamp = datetime.fromtimestamp(data["created_ns"]/1e9).strftime("%Y-%m-%d %H:%M:%S")
    sections = [_note(f"{stamp}　　原片已核收 {ready} / {len(order)} 路")]
    frames, starts, issues, visuals = [], [], [], []
    local = data.get("data", {}).get("local", {})
    for d, i in order:
        name = data["plan"][i-1] or f"机位 {i}"
        if len(name) > 22:
            name = name[:11] + "…" + name[-8:]
        slot = slots[d]
        media = slot.get("media") or {}
        meta = slot.get("meta") or {}
        kind = meta.get("timeSource") or media.get("timeSource")
        total, mapped = media.get("frames"), media.get("host_mapped")
        coverage = "—"
        if kind == "sensor_realtime" and type(total) is int and total > 0 and type(mapped) is int:
            coverage = f"{mapped} / {total}"
        fps = media.get("fps")
        frames.append((name, "已核收" if slot.get("state") == "published" else "待核对",
                       total or "—", _number(fps) if fps else "—", _source({"timeSource":kind}), coverage))
        mode, lead, first, note = start_details(slot, d in local)
        starts.append((name, mode, _number(lead, True), _number(first, True)))
        warnings = [note] if note else []
        if slot.get("state") != "published":
            warnings.append("原片尚未核收")
        if kind == "sensor_realtime" and (not media.get("clock_verified") or mapped != total):
            warnings.append("逐帧时间未全部核实")
        if kind == "host_receive":
            warnings.append("仅有收帧时间，请在视频同步中核对共同事件")
        if media.get("interval_count", 0) > 1:
            warnings.append("时间记录分段，请核对中断区间")
        if media.get("warnings") or meta.get("reason"):
            warnings.append("请查看原片明细")
        for e in slot.get("events", []):
            if e.get("kind") == "visual":
                visuals.append((name, e.get("first_ms","—"), e.get("last_ms","—")))
            elif e.get("kind") == "offline":
                warnings.append("录制期间连接中断")
            elif e.get("kind") == "error" or e.get("early"):
                warnings.append("未正常录制或提前停止")
        if warnings:
            issues.append(f"{name}　" + "。".join(dict.fromkeys(warnings)))
    sections += [_title("录像与时间记录"),
                 _table(("机位", "原片", "帧数", "帧/秒", "时间来源", "已映射帧"), frames)]
    if issues:
        sections += [_note(s) for s in issues[:4]]
        if len(issues) > 4:
            sections.append(_note(f"另有 {len(issues)-4} 路需要复核，详见原片明细。"))
    sections += [_title("开始录制"),
                 _table(("机位", "方式", "指令提前量 · ms", "首帧相对预约 · ms"), starts)]
    if any(r[1] == "预约" for r in starts):
        sections.append(_note("指令提前量为正表示设备提前收到。首帧相对预约为正表示首帧较晚。"))
    if len(order) > 1:
        endpoints = []
        for key, name in (("firstNs", "首帧"), ("lastNs", "末帧")):
            readings = [estimate(slots[d], key) for d, _ in order]
            if all(readings):
                values, errors = zip(*readings)
                endpoints.append((name, _number((max(values)-min(values))/1e6),
                                  _number(sum(sorted(errors)[-2:])/1e6)))
        if endpoints:
            sections += [_title("设备时间估计"),
                         _table(("画面", "机位极差 · ms", "两路校时不确定度之和上限 · ms"), endpoints)]
        intervals = shared_intervals([slots[d] for d, _ in order])
        if intervals:
            duration = sum(b-a for a,b,_ in intervals)/1e9
            text = f"共同时间记录共 {len(intervals)} 段，合计 {duration:.2f} 秒。"
            if any(slots[d].get("media",{}).get("interval_count",0)>256 for d,_ in order):
                text = "部分记录已截短，请查看时间文件核对完整区间。"
            sections.append(_note(text))
    if visuals:
        sections += [_title("共同画面时码"), _table(("机位", "首帧 · ms", "末帧 · ms"), visuals)]
    return "".join(sections)

"""Readable summaries shared by original-video checks and saved analysis timelines."""
from __future__ import annotations

from html import escape
from statistics import median

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import QTextBrowser

from .lab_ui import help_btn


_GUIDE = """**什么时候需要操作？**

普通导入通常直接开始分析。识别完人体后，软件会按共同动作对齐。现场采集会先检查设备时间或共同事件。已有同步记录的试次可以直接查看结果。

**拍摄时怎样留同步标记？**

优先利用各机位都能看见的动作。也可让所有机位拍摄同一块屏幕或同一盏灯，录像前半段变化两次，后半段再变化一次，每次间隔一秒以上。有设备时间时，点「检查明暗标记」核对。手动选帧时可选拍手、起跳或其他清晰的共同瞬间。

**怎样手动同步？**

1. **校时**　选一次所有机位都拍到的清晰变化，例如第一次拍手时双手刚碰到。每路各选一帧，软件据此调整起点。
2. **复核**　另选一次变化，例如第二次拍手。它只用于检查调整后还差多少，不能重复使用校时画面。
3. **查看结果**　核对各机位的剩余偏差。偏差大时先检查是否选了同一次动作。长录像可在开头、中间、结尾分别复核。

**怎样检查电子标定板的黑白变化？**

设备时间可用时，在结果右上角点「检查明暗标记」。保持标记位置固定，前段至少两次、后段至少一次黑白切换。检查可能扫描整段录像。如果明暗变化与设备时间不一致，请逐路核对画面。

**保存后会怎样？**

「保存修订」只记下本次选帧和比较结果。「使用同步结果」会打开用于分析的同步试次，优先复用已有工作视频。原片与已有结果保留在原试次。

**怎样读报告？**

偏差使用毫秒。正值表示该机位较晚，负值表示较早。配对帧时间差反映选帧情况，不能证明相机同时曝光。"""


def help_button(parent):
    button = help_btn(parent, "视频同步", _GUIDE)
    button.setToolTip("何时需要同步，怎样校时和复核")
    return button


def _number(n, signed=False):
    if n is None:
        return "—"
    if abs(n) < .005:
        return "0.00"
    return f"{n:+.2f}" if signed else f"{n:.2f}"


def _title(text):
    return f'<p style="font-size:15px;font-weight:600;margin:15px 0 6px">{escape(text)}</p>'


def _note(text):
    return f'<p style="color:#62625c;margin:6px 0">{escape(text)}</p>'


def _table(columns, rows):
    """Only internally supplied markup. Trial, camera and event names are untrusted text."""
    rows = list(rows)
    if not rows:
        return ""
    # Leave room for QTextDocument's trailing layout pixel at fractional DPI.
    cells = ['<table width="99%" cellspacing="0" cellpadding="6">']
    for i, line in enumerate([columns, *rows]):
        bg = "#efefeb" if not i else "#ffffff" if i % 2 else "#f8f8f6"
        cells.append("<tr>")
        for j, value in enumerate(line):
            align = "left" if j == 0 else "right"
            color = "#5d5d57" if not i else "#252522"
            cells.append(f'<td align="{align}" bgcolor="{bg}" style="color:{color}">{escape(str(value))}</td>')
        cells.append("</tr>")
    return "".join(cells) + "</table>"


def _source(camera):
    return {"host_receive":"电脑收帧", "sensor_realtime":"传感器", "playback_pts":"播放时间"}.get(
        camera.get("timeSource"), "未知")


def _coverage(grid):
    count = grid["complete"]
    total = grid["frames"]
    parts = [_table(("分析帧率", "共同画面", "共同帧占比", "配对时差 P95"),
                    [(f"{grid['fps']:g} 帧/秒", f"{count} / {total}", f"{count / total:.1%}",
                      f"{_number(grid.get('spread_p95_ms'))} ms")])]
    if total > count:
        parts.append(_note(f"{total-count} 个时刻未能配齐画面，工作视频在缺帧处留黑。"))
    if grid.get("rematched_bins") or grid.get("excluded_bins"):
        parts.append(_note(f"按设备时间重新配齐 {grid['rematched_bins']} 个时刻，"
                           f"另有 {grid['excluded_bins']} 个时刻不能保留全部机位。"))
    if grid.get("worst_clock_bound_ms") is not None:
        parts.append(_note(f"计入时钟不确定度后，最大配对时差为 {_number(grid['worst_clock_bound_ms'])} ms。"))
    return "".join(parts)


def _basis(data):
    events = data["events"]
    fit = sum(e["role"] == "fit" for e in events)
    evidence = data.get("time_evidence") or {}
    info = data.get("source") or "手动选帧"
    parts = [_note(f"{info}　·　参照 {data['reference']}　·　校时 {fit} 次　·　独立复核 {len(events)-fit} 次")]
    if evidence.get("channels") and len(evidence["channels"]) > 1:
        parts.append(_note("共同依据　" + "、".join(evidence["channels"]) +
                           "　　最大分歧 " + _number(evidence.get("max_disagreement_ms")) + " ms"))
    return "".join(parts)


def _comparison(data):
    lines = []
    for camera, result in zip(data["cameras"][1:], data["results"]):
        checks = [r for r in result["checks"] if "offset_ms" in r]
        before = max((abs(r["start_ms"]) for r in checks), default=None)
        after = max((abs(r["offset_ms"]) for r in checks), default=None)
        if not checks and not data["windows"]:
            before = max((abs(r["start_ms"]) for r in result["checks"]), default=None)
        limit = max(data["cameras"][0]["step_ms"], camera["step_ms"])
        lines.append([result["camera"], _number(before), _number(after), _number(limit)])
    return _table(("机位", "调整前", "调整后", "较慢机位一帧"), lines)


def overview(data, grid, sensor):
    if sensor:
        return _note("全部机位有可比较的传感器时间，可直接按设备时间配对，无需手动选帧。") + _coverage(grid)
    parts = [_basis(data), _title("复核事件的最大绝对偏差 · ms"), _comparison(data)]
    if grid:
        count, frames = grid["complete"], grid["frames"]
        missing = f"　·　{frames-count} 个时刻未配齐" if count < frames else ""
        parts.append(_note(f"预计共同画面 {count} / {frames} 帧（{count/frames:.1%}）{missing}"))
    if data["windows"] and any(len({c["third"] for c in r["checks"] if "offset_ms" in c}) < 3 for r in data["results"]):
        parts.append(_note("要检查整段是否逐渐错开，可补充开头、中间和结尾的复核事件。"))
    return "".join(parts)


def _event_frames(data):
    cameras = data["cameras"]
    events = data["events"]
    if not events:
        return _note("没有手动或自动标记的事件。")
    parts = [_note("帧号从 1 开始。校时用于调整起点，复核只用于检查调整效果。")]
    # Duplicate the event identifier in each group of columns on a narrow screen.
    for start in range(0, len(cameras), 4):
        parts.append(_table(
            ["事件", *(c["name"] for c in cameras[start:start+4])],
            [[f"{i}　" + ("校时" if e["role"] == "fit" else "复核"), *e["frames"][start:start+4]]
             for i, e in enumerate(events, 1)]))
    return "".join(parts)


def _details(data):
    cameras, spans = data["cameras"], data["windows"]
    notes = [_title("原片与时间来源"),
             _table(("机位", "时间来源", "原片帧数", "典型帧间隔 · ms"),
                    [(c["name"], _source(c), c["frame_count"], _number(c["step_ms"])) for c in cameras])]
    if any(c.get("timeSource") == "host_receive" for c in cameras):
        notes.append(_note("电脑记录的是收到画面的时间，包含采集和解码延迟，无法据此判断曝光时差。"))
    if max(c["step_ms"] for c in cameras) > min(c["step_ms"] for c in cameras) * 1.05:
        notes.append(_note("机位帧率不同，同序帧会逐渐错开。"))
    if spans:
        origin = spans[0]["start_ns"]
        notes.extend([_title("共同时间记录 · 从第一次重叠起算"),
                      _table(("连续段", "开始 · 秒", "结束 · 秒"),
                             [(f"第 {i} 段", f"{(s['start_ns']-origin)/1e9:.3f}", f"{(s['end_ns']-origin)/1e9:.3f}")
                              for i, s in enumerate(spans,1)])])
    else:
        notes.append(_note("缺少连续可比的时间记录，只能比较各路相对自身起点的播放时间。"))
    notes.extend([_title("校时与复核 · 原片帧号"), _event_frames(data)])
    if data["events"]:
        resolution = data.get("resolution_ms")
        notes.append(_note(f"事件参照的时间分辨率为 {resolution:g} ms。" if resolution else "事件参照的时间分辨率未知。"))
    if channels := (data.get("time_evidence") or {}).get("checks"):
        notes.extend([_title("各类事件给出的固定修正 · ms"),
                      _table(("事件依据", "机位", "建议修正"),
                             [(c["channel"], t["name"], _number(v, True))
                              for c in channels for t,v in zip(cameras[1:], c["offsets_ms"])])])
    for r in data["results"]:
        notes.append(_title(f"{r['camera']}　相对 {data['reference']}"))
        timing = "receipt_ms" if r.get("uses_receipt") else "clock_ms"
        label = "含收帧" if timing == "receipt_ms" else "设备时间"
        models = [(f"第 {i} 段", m["samples"], _number(m["offset_ms"],True), _number(m.get("drift_ppm"),True))
                  for i,m in enumerate(r["models"],1) if m]
        if models:
            notes.append(_table(("连续段","校时次数","固定修正 · ms","线性修正 · ppm"),models))
            notes.append(_note("事件同步采用固定修正。线性修正只作比较，至少需要两次校时。"))
        checks = r["checks"]
        if checks:
            notes.extend([_title("复核偏差 · ms"), _note("正值表示该机位较晚，负值表示较早。帧号按参照机位、本机位排列。")])
            notes.append(_table(("时段与原片帧号","按起点",label,"固定修正后","线性修正后"),
                                [[f"{'首中末'[c['third']]}段　{c['frames'][0]} / {c['frames'][1]}",
                                  *[_number(c.get(k),True) for k in ("start_ms",timing,"offset_ms","affine_ms")]]
                                 for c in checks]))
            matched = [(str(c["frames"][1]), c["nearest_frame"], _number(c["nearest_ms"], True),
                        _number(c["pair_ms"], True), _number(c.get("uncertainty_ms")))
                       for c in checks if "nearest_frame" in c]
            if matched:
                notes.extend([_title("时钟选帧对照 · ms"),
                              _table(("本机事件帧","最近帧","事件与最近帧","配对时差","不确定度之和"),matched)])
            medians = []
            for field, method in (("offset_ms", "固定"), ("affine_ms", "线性")):
                same = [c for c in checks if field in c and timing in c]
                if same:
                    medians.append([method, len(same), *[_number(median(abs(c[k]) for c in same))
                                                          for k in ("start_ms", timing, field)]])
            if medians:
                notes.extend([_title("同组复核事件的绝对偏差中位数 · ms"),
                              _table(("修正方式", "复核次数", "按起点", label, "修正后"), medians)])
            if len({c["third"] for c in checks if timing in c})<3:
                notes.append(_note("首、中、末段的复核不完整，无法据此确认整段漂移。"))
        if base := r.get("baseline"):
            notes.extend([_title(f"选帧方式对照 · {base['count']} 帧"),
                          _table(("时钟绝对时差","中位数 · ms","P95 · ms"),
                                 [(mode, *map(_number,base[key])) for mode,key in (("同序帧","same_ms"),("最近帧","nearest_ms"))])])
    notes.append(_note("— 表示缺少依据。时间配对不能证明各机位同时曝光。"))
    return "".join(notes)


def report_html(data=None, *, grid=None, sensor=False, saved=False):
    sections = []
    if grid:
        sections.extend([_title("分析时间轴" if saved else "预计同步结果"),_coverage(grid)])
        if saved:
            sections.append(_note(f"原试次　{grid['source']}"))
        if "indices" in grid:
            rows = []
            for i, indices in enumerate(grid["indices"]):
                track = grid.get("tracks", [])[i] if i<len(grid.get("tracks", [])) else {}
                name = data["cameras"][i]["name"] if data and i<len(data["cameras"]) else f"机位 {track.get('camera', i+1)}"
                rows.append([name, _source(track) if not data else _source(data["cameras"][i]),
                             sum(n>=0 for n in indices), indices.count(-1)])
            sections.append(_table(("机位","时间来源","采用帧数","缺帧数"),rows))
        sections.append(_note("配对时差 P95 表示 95% 的共同画面在所列时间差以内，不能证明同时曝光。"))
    if data:
        if not sensor:
            sections.extend([_title("复核事件的最大绝对偏差 · ms"),_basis(data),_comparison(data)])
        sections.append(_details(data))
    return "".join(sections)


class ReportView(QTextBrowser):
    def __init__(self, name):
        super().__init__()
        self.setAccessibleName(name)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setStyleSheet("QTextBrowser{background:white;border:0;padding:0;}")
        self.document().setDocumentMargin(0)

    def show_report(self, html):
        self.setHtml(html)
        self.verticalScrollBar().setValue(0)

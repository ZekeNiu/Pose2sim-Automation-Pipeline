"""Build an independent analysis trial on a common grid without changing either recording."""
from __future__ import annotations

from datetime import datetime
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from . import paths
from .lab_projects import fresh, _publish_project, videos
from .trial_recordings import _digest, read_sheet

MAP = "source/analysis_time.json"


def _json(path):
    return json.loads(paths.workspace_path(path).read_text(encoding="utf-8"))


def synchronized(root):
    file = root / MAP
    return file.is_file() and _json(file).get("method") in ("mapped_sensor", "event_offset")


def _presentation(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        if len(pts) < 2 or len(set(pts)) != len(pts):
            raise ValueError(f"{path.name} 缺少唯一的逐帧显示时间。")
        return (np.asarray(pts) - pts[0]) * float(stream.time_base) * 1000


def regular_rate(files):
    """Bound accumulated phase error, not just the average container frame rate."""
    rates = []
    for path in files:
        pts = _presentation(path)
        rate = round(1000 * (len(pts) - 1) / pts[-1])
        if rate <= 0 or np.max(np.abs(pts * (rate / 1000) - np.arange(len(pts)))) > .5:
            return False
        rates.append(rate)
    return len(set(rates)) == 1


def _imported_tracks(root):
    from .realtime_alignment import Track
    from .trial_recordings import inspect_sheet
    sheet = read_sheet(root)
    files = videos(root)
    if sheet.trial_id:
        if not inspect_sheet(root, sheet, verify=True).ready:
            raise ValueError("请先在视频页核对机位与原片。")
        sources = {f"cam{r.camera:02d}": r.path for r in sheet.recordings if r.camera}
    else:
        sources = {p.stem: p for p in files}
    if set(sources) != {f.stem for f in files}:
        raise ValueError("原片与工作视频机位不符，请先核对录像。")
    tracks, original = [], {}
    for i, file in enumerate(files, 1):
        source = original[i] = paths.workspace_path(sources[file.stem])
        pts = _presentation(source)
        tracks.append(Track(file.stem, pts.tolist(), [], dict(
            camera=i, key=file.stem, files={"video.mp4": _digest(source)}, timeSource="playback_pts")))
    return tracks, original


def capture_record(project):
    """Only an exact recording set can inherit capture clocks."""
    files = list((project / "source/captures").glob("*/session.json"))
    if not files:
        return None
    sheet = read_sheet(project)
    digests = {r.camera: r.digest for r in sheet.recordings if r.camera is not None}
    if len(digests) < 2:
        return None
    matches = []
    for file in files:
        data = _json(file)
        if data.get("trial_id") != sheet.trial_id or file.parent.name != data.get("capture"):
            continue
        registered = {n: data["devices"][d]["files"][0]["sha256"] for d, n in data["cameras"].items()
                      if data["devices"][d]["state"] == "published"}
        if digests == registered:
            matches.append(data)
    if len(matches) > 1:
        raise ValueError("有多份拍摄记录与原片相符，请核对机位。")
    return next(iter(matches), None)


def revisions(project, record):
    if record is None:
        return []
    folder = paths.workspace_path(project / "source/alignments" / record["capture"])
    return sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)


def _clock_axes(tracks, report):
    from .realtime_alignment import compare, windows

    spans = windows(tracks)
    if len(spans) != 1:
        raise ValueError("没有唯一连续的共同录像时段，请先核对中断及时间记录。")
    if report is not None:
        roles = {role: [e["frames"] for e in report["events"] if e["role"] == role] for role in ("fit", "held")}
        fresh = compare(tracks, roles["fit"], roles["held"])
        if fresh["cameras"] != report["cameras"] or fresh["windows"] != report["windows"]:
            raise ValueError("对时记录与原片或设备不同，请重新核对。")
        if not roles["fit"] or not roles["held"]:
            raise ValueError("请分别填写用于校时和留出核对的事件，再保存对时记录。")
        axes = [np.array(tracks[0].pts)]
        steps = [t.step for t in tracks]
        shifts = [0.]
        for track, result in zip(tracks[1:], fresh["results"]):
            model = result["models"][0]
            errors = [c.get("offset_ms") for c in result["checks"]]
            limit = max(steps[len(axes)], steps[0]) + 1e-9
            if any(e is None or abs(e) > limit for e in errors):
                raise ValueError("留出事件偏差超过一帧或不在共同时间段，请复核原片时间。")
            index = len(axes)
            if any(abs(track.pts[row[index]-1] + model["offset_ms"] - tracks[0].pts[row[0]-1]) > limit
                   for row in roles["fit"]):
                raise ValueError("校时事件之间的时差不一致，请检查误选、丢帧或时钟漂移。")
            # Constant shift: two events alone are insufficient evidence of linear clock drift.
            shifts.append(model["offset_ms"])
            axes.append(np.asarray(track.pts) + model["offset_ms"])
        # Two opposite residuals can each fit the reference and still differ
        # by two frames between non-reference views. Test every pair.
        for event in fresh["events"]:
            corrected = [t + offset for t, offset in zip(event["ms"], shifts)]
            for k in range(2, len(tracks)):
                for j in range(1, k):
                    if abs(corrected[k] - corrected[j]) > max(steps[k], steps[j]) + 1e-9:
                        raise ValueError(f"{tracks[j].name} 与 {tracks[k].name} 的事件相差超过一帧，请核对选帧。")
        method = "event_offset"
    else:
        if any(t.evidence.get("timeSource") != "sensor_realtime" for t in tracks):
            raise ValueError("包含电脑收帧时间，请在「视频同步」中核对共同事件并保存。")
        origin = spans[0]["start_ns"]
        axes = [np.asarray([(c["host_ns"] - origin) / 1e6 if c else np.nan for c in t.clock]) for t in tracks]
        method = "mapped_sensor"
    valid = []
    for t, axis in zip(tracks, axes):
        if len(list(t.runs())) != 1:
            raise ValueError("原片时钟不连续，请先核对原片时间。")
        # Include the leading/trailing receipt delay when event correction changes the overlap.
        lo, hi = next(t.runs())
        valid.append((lo, axis[lo:hi]))
    return valid, method


def sample_grid(axes, fps):
    """One observation per bin and source. No duplicating a frame to hide a gap."""
    if not 1 <= fps <= 240 or len(axes) < 2:
        raise ValueError("分析帧率或机位数量无效。")
    step = 1000 / fps
    if any(len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) for _, t in axes):
        raise ValueError("原片时间有缺失或倒序。")
    start, end = max(t[0] for _, t in axes), min(t[-1] for _, t in axes)
    # Exact last samples may round down by an ulp after rational PTS conversion.
    n = math.floor((end - start) / step + 1e-9) + 1
    if n < 2 or n > 2 * min(len(t) for _, t in axes):
        raise ValueError("没有足够的共同录像时段，或时间戳跨度异常。")
    grid = start + np.arange(n) * step
    indices, deltas = [], []
    for offset, axis in axes:
        right = np.searchsorted(axis, grid).clip(1, len(axis) - 1)
        i = right - (grid - axis[right - 1] <= axis[right] - grid)
        delta = axis[i] - grid
        ok = (delta >= -step / 2) & (delta < step / 2)
        ok[1:] &= ~((np.diff(i) == 0) & ok[:-1])
        indices.append(np.where(ok, i + offset, -1))
        deltas.append(np.where(ok, delta, np.nan))
    valid = np.isfinite(deltas).all(axis=0)
    if valid.mean() < 0.75:
        raise ValueError("共同帧覆盖不足四分之三，请检查时钟、机位和录像中断。")
    skew = np.ptp(np.asarray(deltas)[:, valid], axis=0)
    return dict(start_ms=float(start), fps=fps, frames=n, complete=int(valid.sum()),
                spread_p95_ms=float(np.percentile(skew, 95)), spread_max_ms=float(skew.max()),
                indices=[v.tolist() for v in indices],
                delta_ms=[[round(float(d), 5) if np.isfinite(d) else None for d in a] for a in deltas])


def check_clock_bounds(tracks, data):
    """Bound pair mismatch with both clock errors. A shared start command proves nothing."""
    bounds = []
    maxima = [0.] * len(tracks)
    for indices in zip(*data["indices"]):
        intervals = []
        for k, (t, i) in enumerate(zip(tracks, indices)):
            if i < 0:
                continue
            c = t.clock[i]
            error = c.get("uncertainty_ns")
            if type(error) not in (int, float) or not 0 <= error <= 20_000_000:
                raise ValueError("时钟不确定度缺失或过大，请核对共同事件。")
            maxima[k] = max(maxima[k], error / 1e6)
            intervals.append((c["host_ns"] - error, c["host_ns"] + error))
        if len(intervals) > 1:
            worst = max(hi - lo for a, (_, hi) in enumerate(intervals)
                        for b, (lo, _) in enumerate(intervals) if a != b)
            if worst > 20_000_000:
                raise ValueError("计入时钟不确定度后机位时差超过 20 ms，请核对共同事件。")
            bounds.append(worst / 1e6)
    data["worst_clock_bound_ms"] = max(bounds)
    data["clock_uncertainty_ms"] = maxima


def _screen_sensor_rows(tracks, data):
    """Preserve the grid, never copy frames, and only revisit unsafe bins.

    Work in relative nanoseconds. A different frame is eligible only inside
    the *same* half-open bin. Discard unsupported pairings, not an entire
    recording for a single jitter outlier.
    """
    from .realtime_capture import Frame
    from .realtime_engine import Timeline
    from .realtime_alignment import windows
    from bisect import bisect_left

    origin = windows(tracks)[0]["start_ns"]
    step = 1e9 / data["fps"]
    start = data["start_ms"] * 1e6
    stamps = [[r["host_ns"] - origin if r else None for r in t.clock] for t in tracks]
    runs = [next(t.runs()) for t in tracks]
    matcher = Timeline()
    repaired = rejected = 0
    for row, selected in enumerate(zip(*data["indices"])):
        ranges = []
        for k, i in enumerate(selected):
            if i < 0:
                continue
            err = tracks[k].clock[i].get("uncertainty_ns")
            if type(err) not in (int, float) or not 0 <= err <= 20_000_000:
                break
            ranges.append((stamps[k][i]-err, stamps[k][i]+err))
        else:
            if all(hi-lo <= 20_000_000 for i, (_, hi) in enumerate(ranges)
                   for j, (lo, _) in enumerate(ranges) if i != j):
                continue
        tick = start + row * step
        candidates = {}
        for k, i in enumerate(selected):
            if i < 0:
                continue
            lo, hi = runs[k]
            a = bisect_left(stamps[k], tick - step/2, lo, hi)
            b = bisect_left(stamps[k], tick + step/2, a, hi)
            eligible = []
            for j in range(a, b):
                err = tracks[k].clock[j].get("uncertainty_ns")
                if type(err) in (float, int) and 0 <= err <= 20_000_000:
                    eligible.append(Frame(str(k), j, 0, stamps[k][j]/1e9, "", None, {}, err/1e9))
            if eligible:
                candidates[k] = eligible
        group = matcher._match(candidates, 0)
        if not group and candidates:
            single = min((f for seq in candidates.values() for f in seq),
                         key=lambda f: abs(f.stamp * 1e9 - tick) + f.margin * 1e9)
            group[int(single.device)] = single
        changed = False
        for k, i in enumerate(selected):
            next_i = group[k].index if k in group else -1
            if i == next_i:
                continue
            changed = True
            data["indices"][k][row] = next_i
            data["delta_ms"][k][row] = round((stamps[k][next_i]-tick)/1e6, 5) if next_i >= 0 else None
        if changed:
            if len(group) == len(tracks):
                repaired += 1
            else:
                rejected += 1

    for indices in data["indices"]:
        actual = [i for i in indices if i >= 0]
        if any(x >= y for x, y in zip(actual, actual[1:])):
            raise ValueError("设备时间配对出现重复或倒序，请复核原片。")
    error_ms = np.asarray(data["delta_ms"], float)
    valid = np.isfinite(error_ms).all(axis=0)
    if valid.mean() < .75:
        raise ValueError("计入时钟不确定度后，20 ms 内的共同画面不足四分之三，请核对共同事件。")
    spread = np.ptp(error_ms[:, valid], axis=0)
    data.update(complete=int(valid.sum()), spread_p95_ms=float(np.percentile(spread, 95)),
                spread_max_ms=float(spread.max()), rematched_bins=repaired, excluded_bins=rejected)


def time_grid(tracks, report=None):
    axes, method = _clock_axes(tracks, report)
    fps = min(round(1000*(len(t.pts)-1)/t.pts[-1]) for t in tracks)
    data = sample_grid(axes, fps)
    if method == "mapped_sensor":
        try:
            check_clock_bounds(tracks, data)
        except ValueError:
            _screen_sensor_rows(tracks, data)
            check_clock_bounds(tracks, data)
    return data, method


def _transcode(source, dest, track, indices, fps, size, stopped):
    import av

    timebase = Fraction(1, fps)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source)) as src, av.open(str(dest), "w") as out:
        video = out.add_stream("libx264", rate=fps, options={"preset": "veryfast", "crf": "12"})
        video.width, video.height = size
        video.pix_fmt = "yuv420p"
        pos = count = 0
        for frame in src.decode(video=0):
            if stopped():
                raise InterruptedError("已取消同步。")
            if count % 240 == 0 and shutil.disk_usage(dest.parent).free < 32 * 1024**2:
                raise ValueError("工作区剩余空间不足，请腾出空间后重试。原片已保留。")
            if frame.pts is None or count >= len(track.pts):
                raise ValueError("解码帧与原片时间记录数量不符。")
            if count == 0:
                start = frame.time
            if abs((frame.time - start) * 1000 - track.pts[count]) > 0.05:
                raise ValueError("解码时间与原片记录不符，请核对原片。")
            while pos < len(indices) and indices[pos] in (-1, count):
                if indices[pos] == -1:
                    pixels = np.zeros((size[1], size[0], 3), np.uint8)
                else:
                    if frame.rotation % 90:
                        raise ValueError("原片有非直角旋转，无法确认标定画幅。")
                    pixels = np.rot90(frame.to_ndarray(format="bgr24"), frame.rotation // 90)
                    if pixels.shape[1::-1] != size:
                        raise ValueError("原片的方向或画幅与工作视频不一致。")
                image = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="bgr24")
                image.pts, image.time_base = pos, timebase
                for packet in video.encode(image):
                    out.mux(packet)
                pos += 1
            count += 1
        if pos != len(indices) or count != len(track.pts):
            raise ValueError("原片解码不完整，未生成分析副本。")
        for packet in video.encode():
            out.mux(packet)
    with av.open(str(dest)) as encoded:
        stream = encoded.streams.video[0]
        if stream.frames != len(indices) or stream.average_rate != fps:
            raise ValueError("工作视频帧率或帧数异常。")


def _reuse(workspace, expected, sizes, stopped):
    """Reuse intact sibling work videos only. Never modify a previous trial."""
    from .analysis_inputs import video_sizes
    from .project_folders import hidden
    from .workspace import ProjectWorkspace

    prefix = workspace.project_dir.name[:52] + "_同步_"
    for folder in sorted(workspace.project_dir.parent.iterdir(), reverse=True):
        if not folder.name.startswith(prefix):
            continue
        if stopped():
            raise InterruptedError("已取消同步。")
        try:
            target = ProjectWorkspace(folder.relative_to(paths.PROJECTS_DIR).as_posix())
            root = target.project_dir
            if (not (root / MAP).is_file() or (root / "source/pose_editor.json").exists()
                    or (root / "source/subframe.json").exists()
                    or hidden(target.name) or target.status().calibration_pending):
                continue
            prior = _json(root / MAP)
            if any(prior.get(k) != v for k, v in expected.items() if k != "working"
                   and not (k == "clock_uncertainty_ms" and k not in prior)):
                continue
            # A user may have replaced or added a calibration since the copy.
            current = {p.name: _digest(p) for p in (root / "calibration").glob("*.toml")}
            if current != expected["applied_calibration"]:
                continue
            if verify_timeline(root) and video_sizes(videos(root)) == sizes:
                return target
        except (ValueError, KeyError, AttributeError, TypeError, OSError):
            continue  # Missing, moved or changed projects remain untouched.
    return None


def prepare_trial(w, report_path, log, stopped=lambda: False, *, target_name=None,
                  automatic=None, reuse=True):
    from .realtime_alignment import load_capture
    from .analysis_inputs import check_calibration, video_sizes
    from .lab_projects import copy_calibration, latest_calibration, signature
    from .config_adapter import load_config, config_text

    root = w.project_dir
    before = signature(root)
    record = capture_record(root)
    if not record and (root / "source/captures").exists():
        raise ValueError("找不到与本次机位完全一致的原片时间记录，请先核对机位。")
    if stopped():
        raise InterruptedError("已取消同步。")
    report = automatic
    if automatic and (not record or report_path):
        raise ValueError("请重新核对本次同步的原片与选帧依据。")
    if report_path:
        if report_path not in revisions(root, record):
            raise ValueError("所选对时记录不属于当前拍摄。")
        report = _json(report_path)
        if report.get("trial") != record["trial_id"] or report.get("capture") != record["capture"]:
            raise ValueError("对时记录来自其他试次。")
    if record:
        tracks = load_capture(w, record)
        data, method = time_grid(tracks, report)
        fps = data["fps"]
        original = {r.camera: r.path for r in read_sheet(root).recordings}
    else:
        tracks, original = _imported_tracks(root)
        axes, method = [(0, np.asarray(t.pts)) for t in tracks], "playback"
        fps = min(round(1000 * (len(t.pts) - 1) / t.pts[-1]) for t in tracks)
        data = sample_grid(axes, fps)
    data.update(version=1, method=method, source=w.name, trial=(record or {}).get("trial_id"),
                capture=(record or {}).get("capture"), alignment=report, tracks=[t.evidence for t in tracks], working={})
    sizes = video_sizes(videos(root))
    from .trial_group import calibration_changed
    cal = latest_calibration(root, for_reuse=True)
    if cal and (w.status().calibration_pending or calibration_changed(root)):
        cal = None
    if cal:
        from .capture_geometry import IncompatibleGeometry
        try:
            check_calibration(root, videos(root))
        except IncompatibleGeometry as exc:
            log(f"只处理视频同步，未沿用原标定。{exc}")
            cal = None
    data.update(source_inputs=before, applied_calibration={cal.name: _digest(cal)} if cal else {})
    if record:
        from .capture_geometry import capture_geometry
        data["capture_geometry"] = capture_geometry(root, record)
    if not target_name and reuse:
        prior = _reuse(w, data, sizes, stopped)
        if prior:
            if before != signature(root) or (record and capture_record(root) != record):
                raise ValueError("同步期间项目资料已更改，请重新核对。")
            for t in tracks:
                if _digest(original[t.evidence["camera"]]) != t.evidence["files"]["video.mp4"]:
                    raise ValueError("同步期间原片已改变，请重新核对。")
            log("已找到相同的时间映射和完整工作视频，沿用已有试次。")
            return prior
    # Re-encoding can grow larger than the inputs. Check a lower allocation
    # estimate first, then guard actual free space throughout encoding.
    if shutil.disk_usage(root).free < 32 * 1024**2 + sum(f.stat().st_size for f in original.values()):
        raise ValueError("工作区空间不足以生成同步视频，请腾出空间后重试。原片已保留。")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = root.with_name(f"{root.name[:52]}_同步_{stamp}").relative_to(paths.PROJECTS_DIR).as_posix()
    target = fresh(target_name or name)
    temp = paths.workspace_path(paths.WORKSPACE_ROOT / ".lab" / "timing")
    temp.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        stage = Path(folder) / "trial"
        for t, ix in zip(tracks, data["indices"]):
            number = t.evidence["camera"]
            key = t.evidence.get("key", f"cam{number:02d}")
            if key not in sizes:
                raise ValueError("原片与工作视频的机位名称不一致。")
            log(f"正在对齐机位 {number}，保留原片时间。")
            dest = stage / "videos" / f"{key}.mp4"
            src = original[number]
            _transcode(src, dest, t, ix, fps, sizes[key], stopped)
            if _digest(src) != t.evidence["files"]["video.mp4"]:
                raise ValueError("生成期间原片已改变。")
            data["working"][dest.name] = _digest(dest)
        if cal:
            (stage / "calibration").mkdir()
            copy_calibration(cal, stage)
        if (root / "Config.toml").exists():
            cfg = load_config(root / "Config.toml")
            cfg.setdefault("project", {}).update(frame_rate=fps, frame_range="auto",
                                                 project_dir=str(target.project_dir))
            (stage / "Config.toml").write_text(config_text(cfg), encoding="utf-8")
        (stage / "source").mkdir(exist_ok=True)
        (stage / MAP).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        if stopped():
            raise InterruptedError("已取消同步。")
        if before != signature(root) or (record and capture_record(root) != record):
            raise ValueError("同步期间项目资料已更改，请重新核对。")
        _publish_project(stage, target.project_dir)
    if method == "playback":
        log("已统一各路帧率，请继续按动作同步。")
    else:
        log(f"共同画面 {data['complete']} / {data['frames']} 帧，帧间时差 P95 为 {data['spread_p95_ms']:.1f} ms。")
    return target


def verify_timeline(project):
    path = project / MAP
    if not path.exists():
        return None
    record = _json(path)
    if not record.get("working") or record["working"] != {v.name: _digest(v) for v in videos(project)}:
        raise ValueError("同步试次的录像已改变，请从原试次重新同步。")
    return record

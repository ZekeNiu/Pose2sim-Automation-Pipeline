"""Reproducible stepped playback through the desktop monitor, never an actual camera.

Run with the desktop Python from the repository root. All output stays in a new
scratch workspace. Only the named demo files are read. Device IDs and clocks are synthetic.
"""

from pathlib import Path
from queue import SimpleQueue
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


class Replay:
    def __init__(self, count):
        self.events = SimpleQueue()
        self.frames = {}
        self.images = {}
        self.error = ""
        self.ids = [f"{i:032x}" for i in range(1, count + 1)]

    def open(self):
        pass

    def close(self):
        pass

    def send(self, *a, **kw):
        pass

    def devices(self):
        return {d: {"name": f"演示机位 {i}"} for i, d in enumerate(self.ids, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--count", type=int, choices=(1, 2, 4), default=2)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--installed", type=Path)
    ap.add_argument("--mode", choices=("auto", "mono", "2d"), default="auto")
    ap.add_argument("--quality", choices=("balanced", "fast", "accurate"), default="balanced")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument(
        "--repeat-pair", action="store_true", help="Duplicate two files as a fully visible four-view load"
    )
    args = ap.parse_args()
    folder = args.output.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    os.environ["POSE2SIM_WORKSPACE"] = str(folder)
    if args.installed:
        sys.path.insert(0, str(args.installed.resolve()))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui import desktop
    from pose2sim_pipeline_gui.live_geometry import load_cameras
    from pose2sim_pipeline_gui.realtime_calibration_core import candidate, profiles
    from pose2sim_pipeline_gui.realtime_records import records, Measurement
    from PySide6.QtGui import QFontDatabase

    report = {"name": "timed replay with simulated transport and clocks", "desktop": str(desktop.__file__)}

    def callback(cls, value, tb):
        import traceback

        traceback.print_exception(cls, value, tb)
        report["exception"] = str(value)

    sys.excepthook = callback
    app = QApplication([])
    for face in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
        QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / face))
    desktop.style(app)
    w = desktop.LabWindow()
    ctl = w.mobile.control
    net = ctl.link = Replay(args.count)
    w.show()
    w.open_monitor()
    m = w.monitor
    m.resize(1060, 705)
    app.processEvents()
    m.grab().save(str(folder / "quick.png"))
    s = m.session
    m.mode.setCurrentIndex(m.mode.findData(args.mode))
    m.quality.setCurrentIndex(m.quality.findData(args.quality))
    root = ROOT / "projects/Demo_SinglePerson"
    order = ([3, 4, 3, 4] if args.repeat_pair else [3, 4, 1, 2])[: args.count]
    if args.repeat_pair and args.mode != "2d":
        ap.error("Repeated views cannot be used for triangulation")
    paths = [root / f"source/videos/cam{i:02d}.mp4" for i in order]
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    assert all(cap.isOpened() for cap in caps)
    for d in net.ids:
        p = ctl.phone(d)
        p.online = True
        p.status = dict(state="idle", config=dict(lens="0", width=1088, height=1920, fps=60))
    ctl.map_frame = lambda d, ns: dict(
        host_ns=ns, uncertainty_ns=2_000_000, offset_ns=0, drift_ppm=0, rtt_ns=4_000_000
    )

    def feed(index):
        current = []
        for cap in caps:
            if index % 100 == 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = cap.read()
            assert ok
            current.append(image)
        ns = time.perf_counter_ns()
        for d, image in zip(net.ids, current):
            ctl.phone(d).last = time.monotonic()
            net.frames[d] = (
                time.monotonic(),
                ns,
                index,
                image,
                dict(
                    sensor_ns=ns,
                    rotation=0,
                    width=image.shape[1],
                    height=image.shape[0],
                    frame=index,
                    timeSource="sensor_realtime",
                    session=1,
                ),
            )

    feed(0)
    m.discover()
    m.refresh()
    m.tick()
    for _ in range(4):
        app.processEvents()
    m.grab().save(str(folder / "wall.png"))
    if args.count > 1 and args.mode == "auto":
        cameras = load_cameras(root / "calibration/Calib_qualisys.toml")
        subset = {k: cameras[f"cam{n:02d}"] for k, n in zip(s.views, order) if n >= 3}
        m.apply_calibration(
            *candidate(
                subset, profiles(s.snapshot()), "示例转录，仅测试", {}, scale=True, vertical=True, floor=True
            )
        )
    if not args.preview:
        m.bones.setChecked(True)
        m.metrics.setChecked(True)
        m.three.setChecked(args.mode == "mono" or args.count > 1)
        m.save_data.setChecked(True)
        m.action()
    t = time.perf_counter()
    idx = 0
    next_frame = t

    def pace():
        nonlocal idx, next_frame
        if time.perf_counter() >= next_frame:
            idx += 1
            feed(idx)
            next_frame += 1 / 30
            if time.perf_counter() - next_frame > 0.02:
                next_frame = time.perf_counter() + 0.001
        app.processEvents()
        time.sleep(0.001)

    while time.perf_counter() - t < 18 and not (s.last_result or args.preview):
        pace()
        if m.deferred or report.get("exception"):
            break
    report["warmup"] = time.perf_counter() - t
    print("ready", report["warmup"], s.error, flush=True)
    initial = {k: tile.image.paints for k, tile in m.tiles.items()}
    for tile in m.tiles.values():
        tile.image.receipt_ms.clear()
    start = time.perf_counter()
    start_idx = idx
    while time.perf_counter() - start < args.seconds:
        pace()
    elapsed = time.perf_counter() - start
    delays = {k: list(tile.image.receipt_ms) for k, tile in m.tiles.items()}
    report.update(
        seconds=elapsed,
        input_hz=(idx - start_idx) / elapsed,
        display_hz={k: (tile.image.paints - initial[k]) / elapsed for k, tile in m.tiles.items()},
        receipt_to_paint_ms={k: np.percentile(a, [50, 95, 100]).tolist() for k, a in delays.items() if a},
        issue=s.error,
        invalid=s.invalid,
        model=(s.last_result or {}).get("status"),
    )
    m.grab().save(str(folder / "monitor.png"))
    m.resize(1440, 900)
    for _ in range(8):
        pace()
    m.grab().save(str(folder / "wide.png"))
    if s.recording:
        m.action()
    m.close()
    until = time.monotonic() + 10
    while s.jobs and time.monotonic() < until:
        app.processEvents()
        time.sleep(0.02)
    if s.saved and records(s.saved.project_dir):
        journal = Measurement(records(s.saved.project_dir)[0])
        result = [journal.at(i)["result"] for i in range(len(journal.times))]
        report.update(
            samples=len(journal.times),
            counts={dim: sum(d[1] == dim for d in journal.data) for dim in ("2d", "mono", "3d")},
            valid2d={k: sum(bool(r["points2d"].get(k)) for r in result) for k in initial},
            valid_metrics={
                k: sum(r["metrics"].get(k) is not None for r in result)
                for k in ("left_knee_deg", "left_knee_deg_s", "pelvis_speed_m_s", "com_speed_m_s")
            },
        )
    for cap in caps:
        cap.release()
    w.close()
    print(report, flush=True)
    (folder / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert not report.get("exception") and not report.get("issue")
    assert all(report["display_hz"].values())
    if not args.preview:
        assert report.get("samples", 0) > 0


if __name__ == "__main__":
    main()

"""Replay generated H.264 recordings through the shipping optical event path.

Run as python -m scripts.audit_optical_marker OUTPUT [--capture BROWSER_DIRECTORY].
The optional capture consists of dark.png, light.png and browser.json containing
the monotonic DOM transition times (edges[i][0], ms). No camera or server access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np

from pose2sim_pipeline_gui import paths
from pose2sim_pipeline_gui import timing_estimator as estimator
from pose2sim_pipeline_gui.realtime_alignment import Track

CASES = {
    "screen": (30, 30),
    "second_take": (25, 60, 30),
    "circle": (24, 30),
    "bar": (30, 60),
    "narrow": (30, 30),
    "tiny": (30, 30),
    "small": (30, 30),
    "global": (25, 30),
    "missed": (30, 30),
    "competing": (30, 30),
    "weak": (30, 30),
    "ambient_drift": (30, 30),
    "ambient_unrelated": (30, 30),
    "ambient_shared": (30, 30),
    **{f"ambient_lag_{lag}": (30, 30) for lag in range(40, 281, 40)},
    "moving_light": (25, 30),
    "long_exposure": (25, 30),
    "short": (25, 30),
    "ambiguous_clock": (30, 30),
}


def surface(case, state, view, images):
    # Work at the application's 160-pixel detection scale.
    scene = np.full((96, 160), 115, np.uint8)
    value = [20, 224][state]
    x = 18 + view * 30
    if case in ("global", "ambient_shared", "ambient_unrelated") or case.startswith("ambient_lag_"):
        scene[:] = (80, 150)[state]
    elif case == "circle":
        cv2.circle(scene, (x, 45), 8, value, -1)
    elif case == "bar":
        scene[31:51, x : x + 10] = value
    elif case == "moving_light":
        scene[31:51, 12:22] = value
    elif case == "narrow":
        scene[28:62, x : x + 6] = value
    elif case == "tiny":
        scene[34:39, x : x + 5] = value
    elif case == "small":
        scene[34:42, x : x + 8] = value
    elif case == "weak":
        scene[30:54, x : x + 24] = (98, 148)[state]
    elif images is not None:
        scene[28:64, x : x + 48] = images[state]
    else:
        scene[30:54, x : x + 24] = value
    return scene


def recording(root, case, view, fps, edges, duration, images):
    starts = (0, 83, 123)
    start = starts[view]
    path = root / f"view{view}.mp4"
    phases = [surface(case, s, view, images) for s in (0, 1)]
    stamps = np.arange(int(duration * fps / 1000)) * 1000 / fps
    if case == "missed" and view == 1:
        edges = np.delete(edges, [1, 2])
    if case == "ambient_unrelated" and view == 1:
        edges = edges + 510
    if case.startswith("ambient_lag_") and view == 1:
        edges = edges + int(case.rsplit("_", 1)[1])
    if case == "second_take":
        phases.reverse()  # The first take ended on the seventh (light) state.
    with av.open(str(path), "w") as media:
        stream = media.add_stream("libx264", rate=fps, options={"crf": "14", "preset": "ultrafast"})
        stream.width, stream.height = 160, 96
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        for ms in stamps:
            tick = ms + start
            event = int(np.searchsorted(edges, tick, side="right"))
            state = event % 2
            pixels = phases[state].copy()
            if case == "moving_light":
                pixels = np.roll(pixels, round(108 * tick / duration), axis=1)
            if case == "long_exposure" and event and tick - edges[event - 1] < 1000 / fps:
                pixels = cv2.addWeighted(phases[0], 0.5, phases[1], 0.5, 0)
            if case == "competing":
                other = int(np.searchsorted(edges, tick - 550)) % 2
                pixels[16:34, 125:145] = [18, 220][other]
            if case == "ambient_drift":
                pixels[:] = int(112 + 47 * np.sin(tick / 640))
            frame = av.VideoFrame.from_ndarray(pixels, format="gray")
            for packet in stream.encode(frame):
                media.mux(packet)
        for packet in stream.encode():
            media.mux(packet)
    latency = 420 if case == "ambiguous_clock" and view == 1 else 32 * view
    clock = [
        {
            "host_ns": round((5000 + ms + start + latency) * 1e6),
            "segment": "host_receive",
            "uncertainty_ns": None,
        }
        for ms in stamps
    ]
    return Track(f"view{view}", stamps.tolist(), clock, {"timeSource": "host_receive"}, source=path)


def audit(root, case, edges, images=None):
    root = paths.workspace_path(root.absolute())
    root.mkdir(parents=True, exist_ok=False)
    # Two separate recordings from one continuously running display.
    if case == "second_take":
        edges = edges[7:14] - edges[6] - 600
    elif case == "short":
        edges = edges[:2]
    else:
        edges = edges[:7]
    duration = float(edges[-1] + 500)
    tracks = [recording(root, case, v, fps, edges, duration, images) for v, fps in enumerate(CASES[case])]
    w = SimpleNamespace(project_dir=root)
    _sensor, report, note = estimator.recommend(w, {"capture": "synthetic"}, tracks, check_light=True)
    result = {"fps": CASES[case], "transitions_ms": edges.tolist(), "accepted": bool(report), "note": note}
    if report:
        observed = [r["models"][0]["offset_ms"] for r in report["results"]]
        # Independent of the held-out event residual. The synthetic original
        # recording start times are known before sampling or video encoding.
        truth = [83, 123][: len(observed)]
        evidence = report["time_evidence"]
        result.update(
            truth_ms=truth,
            estimated_ms=observed,
            error_ms=[o - x for x, o in zip(truth, observed)],
            fit=evidence["fit_count"],
            held=evidence["held_count"],
            worst_held_ms=evidence["worst_held_ms"],
        )
    return result


def inputs(capture):
    if capture is None:
        return np.cumsum(
            [1600, 2100, 1850, 2600, 1600, 2350, 2100, 1850, 1600, 2350, 1850, 2600, 2100, 1600]
        ), None
    browser = json.loads((capture / "browser.json").read_bytes())
    edges = np.asarray([row[0] for row in browser["edges"]])
    if len(edges) < 14 or min(np.diff(edges)) < 1599:
        raise ValueError("Need 14 distinct browser transitions")
    images = [
        cv2.resize(
            cv2.imdecode(np.frombuffer((capture / name).read_bytes(), np.uint8), 0),
            (48, 36),
            interpolation=cv2.INTER_AREA,
        )
        for name in ("dark.png", "light.png")
    ]
    return edges, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", type=Path)
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error("Choose a new output directory under the workspace")
    edges, images = inputs(opts.capture)
    results = {}
    for case in CASES:
        result = results[case] = audit(opts.output / case, case, edges, images)
        print(case, result["accepted"], result.get("error_ms"), result.get("worst_held_ms"), flush=True)
    (opts.output / "audit.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

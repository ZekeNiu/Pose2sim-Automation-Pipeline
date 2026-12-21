"""Recover evidence for pre-manifest trials by reproducing their Pose2Sim video."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import toml

from .paths import CODE_ROOT


# Pose2Sim.setup_model_class_mode also accepts custom Python expressions.
# Only the built-in skeletons below are suitable for unattended replay.
_MODELS = {
    "BODY_WITH_FEET": ("HALPE_26", 26),
    "HALPE_26": ("HALPE_26", 26),
    "LOWER_BODY": ("HALPE_26_LOWER", 26),
    "BODY": ("COCO_17", 17),
    "COCO_17": ("COCO_17", 17),
    "WHOLE_BODY": ("COCO_133", 133),
    "COCO_133": ("COCO_133", 133),
    "WHOLE_BODY_WRIST": ("COCO_133_WRIST", 133),
    "HAND": ("HAND_21", 21),
    "FACE": ("FACE_106", 106),
    "ANIMAL": ("ANIMAL2D_17", 17),
}


def _settings(trial):
    pose = {}
    for folder in (trial.parent, trial):
        config = folder / "Config.toml"
        if config.is_file():
            pose.update(toml.load(config).get("pose", {}))
    model = pose.get("pose_model", "Body_with_feet").upper()
    # The historical releases without a blur_faces option rendered unblurred frames.
    blur = pose.get("blur_faces", False)
    if model not in _MODELS or not isinstance(blur, bool):
        raise ValueError("Unsupported historical overlay")
    return model, blur


@contextmanager
def _opened(stream):
    try:
        if not stream.isOpened():
            raise OSError("Video codec unavailable")
        yield stream
    finally:
        stream.release()


def _render(job, output):
    # Import on the main thread of a child only. Pose2Sim.common initializes
    # Matplotlib and can create a Qt window at import time.
    import cv2
    import numpy as np
    from Pose2Sim import common, skeletons

    name, width = _MODELS[job["model"]]
    skeleton = getattr(skeletons, name)
    face_ids = None
    if job["blur"]:
        from Pose2Sim.poseEstimation import get_face_keypoint_ids
        from Pose2Sim.Utilities.face_blurring import blur_faces_in_frame

        face_ids = get_face_keypoint_ids(skeleton)
    files = job["raw"]
    with _opened(cv2.VideoCapture(job["video"])) as cap:
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = round(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or any(n <= 0 or n % 2 for n in size) or cap.get(cv2.CAP_PROP_FRAME_COUNT) != len(files):
            return False
        with _opened(cv2.VideoCapture(job["overlay"])) as original:
            if original.get(cv2.CAP_PROP_FRAME_COUNT) != len(files):
                return False
            ok, first = original.read()
            if not ok or first.shape[1::-1] != size:
                return False

        def writer(path):
            return _opened(cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size))

        with writer(output) as stream:
            for index, path in enumerate(files):
                ok, image = cap.read()
                if not ok or image.shape[1::-1] != size:
                    return False
                people = json.loads(Path(path).read_text(encoding="utf-8-sig"))["people"]
                points = [np.asarray(p["pose_keypoints_2d"], dtype=float).reshape(width, 3) for p in people]
                x, y, scores = ([p[:, i] for p in points] for i in range(3))
                if face_ids:
                    image = blur_faces_in_frame(image, [p[:, :2] for p in points], scores, face_ids)
                image = common.draw_bounding_box(image, x, y, colors=common.colors, fontSize=2,
                                                 thickness=common.thickness)
                image = common.draw_keypts(image, x, y, scores, cmap_str="RdYlGn")
                image = common.draw_skel(image, x, y, skeleton)
                if index == 0:
                    # A single encoded I-frame can reject the wrong camera early.
                    # A match here never authorizes playback.
                    sample = output.with_name("first.mp4")
                    with writer(sample) as probe:
                        probe.write(image)
                    with _opened(cv2.VideoCapture(str(sample))) as reader:
                        ok, decoded = reader.read()
                        if not ok or not np.array_equal(decoded, first):
                            return False
                stream.write(image)
            return not cap.grab()


def _sha256(path, stop):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            if stop.is_set():
                return None
            digest.update(block)
    return digest.digest()


def matches_overlay(video: Path, raw: dict[int, Path], overlay: Path, stop: threading.Event) -> bool:
    """Require exact reconstruction of the complete recorded overlay, including MP4 metadata.

    The caller separately verifies the source timeline and the mapping between
    raw and synchronized detections. A negative result is inconclusive.
    """
    try:
        if stop.is_set() or not raw or not overlay.is_file() or not video.is_file() or video.samefile(overlay):
            return False
        model, blur = _settings(overlay.parent.parent)
        files = []
        for i in range(len(raw)):
            if stop.is_set() or i not in raw:
                return False
            files.append(str(raw[i].absolute()))
        job = dict(video=str(video.absolute()), overlay=str(overlay.absolute()), raw=files, model=model, blur=blur)
        with tempfile.TemporaryDirectory(prefix="motionlab-overlay-") as tmp:
            spec = Path(tmp) / "frames.json"
            spec.write_text(json.dumps(job), encoding="utf-8")
            result = Path(tmp) / "rebuilt.mp4"
            deadline = time.monotonic() + 45 + len(files) * 0.25
            python = os.environ.get("POSE2SIM_GUI_PYTHON") or sys.executable
            with subprocess.Popen(
                [python, "-B", "-m", "pose2sim_pipeline_gui.legacy_overlay", str(spec)],
                cwd=CODE_ROOT, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as worker:
                while worker.poll() is None:
                    if stop.wait(0.1) or time.monotonic() >= deadline:
                        worker.kill()
                        return False
                if worker.returncode or stop.is_set():
                    return False
            if result.stat().st_size != overlay.stat().st_size or not result.stat().st_size:
                return False
            expected = _sha256(overlay, stop)
            return expected is not None and _sha256(result, stop) == expected and not stop.is_set()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError):
        return False


if __name__ == "__main__":
    spec = Path(sys.argv[1])
    raise SystemExit(0 if _render(json.loads(spec.read_text(encoding="utf-8")), spec.with_name("rebuilt.mp4")) else 1)

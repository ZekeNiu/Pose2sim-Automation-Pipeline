"""Link working recordings to their detections independently of camera sync.

Analysis and revision manifests identify the original bytes. Some older runs
only have an annotated video. For those, a byte-for-byte reproduction with
the saved detections establishes the source. A second encoding is accepted
only for an independently identified source and an exact, frame-preserving
reproduction. Nothing in this module infers a camera offset.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading

from . import paths

MISMATCH = "录像内容不符"
UNKNOWN = "录像来源不明"
STALE = "录像晚于检测"
CANCELLED = "核对取消"


def file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path, stop):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            if stop.is_set():
                raise InterruptedError
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("无效的录像记录")
    return data


def _declared(video):
    trial = video.parent.parent
    hashes = []
    for root in (trial, trial.parent):
        manifest = root / "source/motionlab_inputs.json"
        if manifest.is_file():
            hashes.append(_read(manifest).get(video.relative_to(root).as_posix()))
    revision = trial / "source/pose_editor.json"
    if revision.is_file():
        saved = _read(revision)
        if "video_sha256" in saved:
            hashes.append(saved["video_sha256"].get(video.name))
    if any(not isinstance(h, str) or not re.fullmatch("[a-fA-F0-9]{64}", h) for h in hashes):
        raise ValueError("录像校验记录不完整")
    return {h.lower() for h in hashes}, revision.is_file()


def _cache(video, root=None):
    # Keep replay read-only for the trial. A new detection layer or workspace
    # has to provide its own evidence. Never write to a path from a manifest.
    key = hashlib.sha256(str(video.absolute()).encode()).hexdigest()
    return (root or paths.WORKSPACE_ROOT) / ".lab/video-evidence" / (key + ".json")


def copy_replay_cache(video, staged_video, stage_root):
    """Keep a private report refresh consistent with the read-only trial."""
    from .live_sources import _pose_files

    cache = _cache(video)
    if not cache.is_file():
        return
    try:
        target = paths.assert_under_workspace(_cache(staged_video, stage_root))
        if not target.is_relative_to(stage_root) or not staged_video.is_relative_to(stage_root):
            return
        proof = _read(cache)
        stop = threading.Event()
        if proof.get("version") != 1 or proof.get("video") != _digest(staged_video, stop):
            return
        pose = staged_video.parent.parent / "pose"
        if proof.get("detections") != _detections(_pose_files(pose / (video.stem + "_json")), stop):
            return
        if proof.get("overlay") and proof["overlay"] != _digest(pose / (video.stem + "_pose.mp4"), stop):
            return
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps(proof), encoding="utf-8")
    except (OSError, ValueError):
        return  # Missing proof changes the report hint and cannot authorize playback.


def _save(video, data):
    path = _cache(video)
    if not video.resolve().is_relative_to(paths.WORKSPACE_ROOT.resolve()):
        return
    if paths.assert_under_workspace(path) != path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / "proof"
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        out.replace(path)


def _detections(raw, stop):
    digest = hashlib.sha256()
    for n in sorted(raw):
        digest.update(f"{n}:{_digest(raw[n], stop)}\n".encode())
    return digest.hexdigest()


def _same_timeline(a, b):
    import numpy as np

    return ((a.width, a.height) == (b.width, b.height)
            and np.array_equal(a.times, b.times) and a.fps == b.fps)


def _reproduces(source, working, expected, count, stop):
    """Replay the import codec with frame duplication and dropping disabled."""
    from .forcepose_data import probe_timeline
    from .video import build_normalize_command

    if stop.is_set():
        raise InterruptedError
    original = probe_timeline(source)
    if len(original.times) != count or stop.is_set() or not _same_timeline(original, probe_timeline(working)):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "encoded.mp4"
        cmd = build_normalize_command(source, output)
        cmd[-1:-1] = ["-fps_mode", "passthrough"]
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as encoder:
            while encoder.poll() is None:
                if stop.wait(.1):
                    encoder.kill()
                    raise InterruptedError
            return encoder.returncode == 0 and _digest(output, stop) == expected


def _recover(video, raw, overlay, current, declared, stop):
    if not raw or min(raw) != 0 or max(raw) + 1 != len(raw):
        return None
    retained = video.parent.parent / "source/videos" / video.name
    candidates = [video]
    if retained.is_file() and not retained.is_symlink() and retained.resolve().is_relative_to(video.parent.parent.resolve()):
        candidates.insert(0, retained)
    if declared:
        candidates = [p for p in candidates if p != video]
    for source in candidates:
        baseline = _digest(source, stop)
        if declared:
            if baseline != declared:
                continue
        else:
            from .legacy_overlay import matches_overlay

            if not matches_overlay(source, raw, overlay, stop):
                continue
        if baseline != current and not _reproduces(source, video, current, len(raw), stop):
            # An authenticated older stream takes precedence over a new
            # container that might render the same frames at different times.
            return None
        if baseline == _digest(source, stop):
            return baseline
    return None


def _check(video, raw, newer, stop, sample, recover):
    declared, edited = _declared(video)
    if len(declared) > 1:
        return MISMATCH
    expected = next(iter(declared), None)
    cache = _cache(video)
    overlay = video.parent.parent / "pose" / (video.stem + "_pose.mp4")
    # An unsigned older project without a replacement signal retains its
    # original frame checks. It is never issued a new proof from file times.
    if not expected and not cache.is_file() and not newer:
        imported = video.parent.parent / "source/videos/.imported"
        if not imported.is_file():
            return ""
        import_time = imported.stat().st_mtime_ns
        if not any(p.stat().st_mtime_ns < import_time for p in raw.values()):
            return ""
    if not expected and not cache.is_file() and (sample or edited or not overlay.is_file()):
        return STALE
    if sample and video.stat().st_size > 8 * 2**20:
        return ""  # Bounded report scan, no playback authorization.
    current = _digest(video, stop)
    if expected == current:
        return ""
    if edited:
        return MISMATCH if expected else UNKNOWN
    saved = _read(cache) if cache.is_file() else {}
    if sample:
        if saved.get("video") == current and saved.get("declared") == expected:
            return ""
        return MISMATCH if expected or saved else STALE
    if not expected and not overlay.is_file():
        return UNKNOWN
    evidence = dict(version=1, video=current, declared=expected,
                    overlay=None if expected else _digest(overlay, stop),
                    detections=_detections(raw, stop), frames=len(raw))
    if all(saved.get(k) == v for k, v in evidence.items()) and saved.get("source"):
        return ""
    if recover:
        baseline = _recover(video, raw, overlay, current, expected, stop)
        if baseline and not stop.is_set():
            if (current != _digest(video, stop) or evidence["detections"] != _detections(raw, stop)
                    or (not expected and evidence["overlay"] != _digest(overlay, stop))):
                return MISMATCH
            try:
                _save(video, {**evidence, "source": baseline})
            except (OSError, ValueError):
                pass  # A read-only workspace may verify without retaining the cache.
            return ""
    return MISMATCH if expected else UNKNOWN


def video_issue(video: Path, raw: dict[int, Path], newer: bool, stop: threading.Event | None = None,
                *, sample=False, recover=True) -> str:
    """An empty result permits continuing with independent frame checks.

    sample=True is for UI hints only. No import or inference is run by reports.
    """
    stop = stop or threading.Event()
    if stop.is_set():
        return CANCELLED
    try:
        before = file_version(video)
        issue = _check(video, raw, newer, stop, sample, recover)
        if stop.is_set():
            return CANCELLED
        return issue if before == file_version(video) else MISMATCH
    except InterruptedError:
        return CANCELLED
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError):
        return UNKNOWN

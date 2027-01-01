"""Resumable phone uploads, scoped to the project that was armed.

The inbox is local to the workspace. The project keeps a portable, read-only
snapshot of the evidence, never an authorization to receive another upload.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from uuid import uuid4

from . import analysis_run, capture_media, paths, project_folders, project_locations
from . import trial_group, trial_recordings as recordings
from .workspace import ProjectWorkspace


_LIMITS = {"video.mp4": 64 << 30, "frames.jsonl": 1 << 30, "meta.json": 256 << 10}
_ID = re.compile("[0-9a-f]{32}")
_HASH = re.compile("[0-9a-f]{64}")
_LOCK = threading.RLock()


def _identifier(key):
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise ValueError("拍摄或手机标识无效。")
    return key


def _manifest(files):
    if not isinstance(files, list) or len(files) != len(_LIMITS):
        raise ValueError("文件清单不完整，请在手机上核对原片和时间记录。")
    result = {}
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("手机端文件清单无效。")
        name, size, digest = (item.get(key) for key in ("name", "size", "sha256"))
        if (not isinstance(name, str) or name not in _LIMITS or name in result
                or type(size) is not int or not 0 < size <= _LIMITS[name]
                or not isinstance(digest, str) or not _HASH.fullmatch(digest)):
            raise ValueError("文件名、大小或校验值有误，请核对手机端文件清单。")
        result[name] = dict(name=name, size=size, sha256=digest)
    return [result[name] for name in _LIMITS]


def _inbox():
    return paths.workspace_path(paths.WORKSPACE_ROOT / ".lab/captures")


def _task(capture):
    return paths.workspace_path(_inbox() / _identifier(capture))


def _folder(capture, device):
    return paths.workspace_path(_task(capture) / _identifier(device))


def _session(file, capture):
    try:
        data = json.loads(paths.workspace_path(file).read_bytes())
        if data["version"] != 1 or data["capture"] != capture or data["cameras"].keys() != data["devices"].keys():
            raise ValueError
        for key, slot in data["devices"].items():
            _identifier(key)
            if slot["files"]:
                _manifest(slot["files"])
        return data
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"拍摄记录损坏，请从备份恢复。{file}") from exc


def _save(target, data):
    paths.workspace_path(target)
    stream = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _lock(capture, name="session", timeout=1500):
    """Separate small updates from slow per-take media verification."""
    from PySide6.QtCore import QLockFile

    lock = QLockFile(str(paths.workspace_path(_task(capture) / f"{name}.lock")))
    lock.setStaleLockTime(0)
    if not lock.tryLock(timeout):
        raise ValueError("正在处理本次录像，请稍后重试。")
    try:
        yield
    finally:
        lock.unlock()


def _slot(data, device):
    if _identifier(device) not in data["devices"]:
        raise ValueError("这台手机未参与本次拍摄，请检查机位和拍摄编号。")
    return data["devices"][device]


def _offsets(data, device):
    slot = _slot(data, device)
    offsets = {}
    for item in slot["files"]:
        name = item["name"]
        target = paths.workspace_path(_folder(data["capture"], device) / name)
        if slot["state"] == "published":
            length = item["size"]
        else:
            length = target.stat().st_size if target.exists() else 0
        if length > item["size"]:
            raise ValueError("暂存文件长度超过手机原片，请核对暂存目录。")
        offsets[name] = length
    return offsets


def _owner(data):
    """A path or trial id alone may refer to a new project or a legitimate copy."""
    path = paths.project_dir(data["project"])
    if project_locations._identity(path, optional=True) != data["identity"]:
        matches = [key for key in project_folders.projects()
                   if project_locations._identity(paths.project_dir(key), optional=True) == data["identity"]]
        if len(matches) != 1:
            raise ValueError("未找到原项目目录，请恢复项目或在项目页核对移动记录后重试。")
        path = paths.project_dir(matches[0])
    w = ProjectWorkspace(path.relative_to(paths.PROJECTS_DIR).as_posix())
    if (project_locations._identity(w.project_dir) != data["identity"]
            or project_locations._member(w.project_dir) != data["member"]):
        raise ValueError("原项目身份或修订已改变，已保留暂存录像。请核对项目。")
    return w


def _guard(w, data):
    project_folders.check_project_key(w.name)
    if (project_locations._identity(w.project_dir) != data["identity"]
            or project_locations._member(w.project_dir) != data["member"]
            or trial_group.info(w).layout != data["layout"]):
        raise ValueError("项目或机位布置已改变，请核对拍摄时的项目。")
    for relative in (recordings.RECORD, "videos"):
        paths.workspace_path(w.project_dir / relative)
    sheet = recordings.read_sheet(w.project_dir)
    if (w.status().is_batch or sheet.trial_id != data["trial_id"] or list(sheet.plan) != data["plan"]
            or recordings.inspect_sheet(w.project_dir, sheet, verify=True) != recordings.assess(sheet)):
        raise ValueError("项目录像或机位计划已改变，已保留暂存原片。请核对原项目。")
    expected = {data["cameras"][key]: row["files"][0]["sha256"]
                for key, row in data["devices"].items() if row["state"] in ("verified", "published")}
    if any(expected.get(row.camera) != row.digest for row in sheet.recordings):
        raise ValueError("项目中已有其他录像，请核对本次拍摄记录。原有资料已保留。")
    if any(not any(r.camera == data["cameras"][d] for r in sheet.recordings)
           for d, row in data["devices"].items() if row["state"] == "published"):
        raise ValueError("已收回的原片与项目记录不符，请先恢复原片。")
    return sheet


class CaptureStore:
    def evidence(self, w, capture) -> Path:
        return paths.workspace_path(w.project_dir / "source/captures" / _identifier(capture))

    def begin(self, w, capture: str, cameras: dict[str, int], **details):
        """Freeze one existing, empty measurement immediately before issuing START."""
        with _LOCK, analysis_run._exclusive(w):
            project_folders.check_project_key(w.name)
            sheet = recordings.read_sheet(w.project_dir)
            member = trial_group.info(w)
            if (not sheet.trial_id or member.trial_id != sheet.trial_id or not sheet.plan
                    or any(type(n) is not int for n in cameras.values())
                    or sorted(cameras.values()) != list(range(1, len(sheet.plan) + 1))):
                raise ValueError("请先保存机位计划，每个机位需分配一台不同的手机。")
            if (sheet.recordings or w.status().is_batch or recordings.protected(w, sheet)
                    or recordings.assess(sheet).conflicts
                    or recordings.inspect_sheet(w.project_dir, sheet) != recordings.assess(sheet)
                    or self.list_for(w)):
                raise ValueError("项目已有拍摄记录、录像或结果。请新建项目后拍摄。")
            data = dict(version=1, capture=_identifier(capture), created_ns=time.time_ns(), error="",
                        project=w.name, identity=project_locations._identity(w.project_dir),
                        member=project_locations._member(w.project_dir), trial_id=sheet.trial_id,
                        layout=member.layout, plan=list(sheet.plan), cameras=dict(cameras), data=details,
                        devices={_identifier(device): dict(state="waiting", message="待回传", received=0,
                                                         total=0, files=[], events=[], media={}, meta={})
                                 for device in cameras})
            task = _task(capture)
            task.mkdir(parents=True)
            local = self.evidence(w, capture)
            local.mkdir(parents=True)
            _save(task / "session.json", data)
            _save(local / "session.json", data)
            return data

    def status(self, capture) -> dict:
        with _LOCK:
            data = _session(_task(capture) / "session.json", capture)
            for device, slot in data["devices"].items():
                if slot["state"] != "published":
                    slot["received"] = sum(_offsets(data, device).values())
            return data

    def list_all(self) -> list[dict]:
        rows = []
        for path in _inbox().glob("*/session.json"):
            try:
                rows.append(self.status(path.parent.name))
            except (OSError, ValueError):
                continue   # A damaged task must not prevent recovery of other captures.
        return sorted(rows, key=lambda item: item["created_ns"], reverse=True)

    def list_for(self, w) -> list[dict]:
        rows = []
        identity = project_locations._identity(w.project_dir)
        for file in paths.workspace_path(w.project_dir / "source/captures").glob("*/session.json"):
            capture = _identifier(file.parent.name)
            local = _session(file, capture)
            record = dict(local, read_only=True)
            if identity == local["identity"] and (_task(capture) / "session.json").is_file():
                current = self.status(capture)
                if current["identity"] == identity and current["member"] == local["member"]:
                    record = current
            sheet = recordings.read_sheet(w.project_dir)
            actual = {(row.camera, row.digest) for row in sheet.recordings}
            original = {(record["cameras"][key], slot["files"][0]["sha256"])
                        for key, slot in record["devices"].items() if slot["state"] == "published"}
            if original and (not original.issubset(actual) or sheet.trial_id != record["trial_id"]):
                # The operator may have deliberately changed channels or replaced
                # a file. The old timing evidence cannot be attached to new input.
                record.update(historical=True, read_only=True,
                              error="项目录像已更正。这里显示的是拍摄时的原始记录。")
            rows.append(record)
        return sorted(rows, key=lambda item: item["created_ns"], reverse=True)

    @contextmanager
    def _change(self, capture, *, mirror=False):
        with _LOCK, _lock(capture):
            data = self.status(capture)
            yield data
            _save(_task(capture) / "session.json", data)
            if mirror:
                try:
                    file = self.evidence(_owner(data), capture) / "session.json"
                    if _session(file, capture)["identity"] == data["identity"]:
                        _save(file, data)
                except (OSError, ValueError):
                    # A project may be moving in Explorer. The inbox stays authoritative.
                    pass

    def event(self, capture, device, **entry):
        with self._change(capture, mirror=True) as data:
            entry.setdefault("host_ns", time.monotonic_ns())
            _slot(data, device)["events"].append(entry)

    def offer(self, capture, device, files: list[dict]) -> dict[str, int]:
        files = _manifest(files)
        with self._change(capture) as data:
            slot = _slot(data, device)
            if slot["files"] and slot["files"] != files:
                raise ValueError("同一拍摄编号收到了不同文件。原件已保留，请核对手机。")
            folder = _folder(capture, device)
            folder.mkdir(exist_ok=True)
            slot["files"] = files
            slot["total"] = sum(item["size"] for item in files)
            offsets = _offsets(data, device)
            if slot["state"] in ("error", "waiting", "receiving"):
                slot.update(state="receiving", message="正在回传")
            return offsets

    def write(self, capture, device, name, offset: int, data: bytes, sha256: str) -> int:
        """Only a verified, flushed prefix can be resumed. Never seek over a gap."""
        if (not isinstance(name, str) or name not in _LIMITS or type(offset) is not int or offset < 0
                or not data or len(data) > 4 * 1024 * 1024
                or hashlib.sha256(data).hexdigest() != sha256):
            raise ValueError("回传数据块校验失败，请重传该文件。")
        with _LOCK, _lock(capture):
            record = _session(_task(capture) / "session.json", capture)
            slot = _slot(record, device)
            item = next((f for f in slot["files"] if f["name"] == name), None)
            if not item or offset + len(data) > item["size"] or slot["state"] != "receiving":
                raise ValueError("回传范围或状态不符，请重新核对文件清单。")
            target = paths.workspace_path(_folder(capture, device) / name)
            with target.open("r+b" if target.exists() else "xb+") as out:
                end = out.seek(0, os.SEEK_END)
                if offset < end and offset + len(data) <= end:
                    out.seek(offset)
                    if out.read(len(data)) == data:
                        return end
                if offset != end:
                    raise ValueError("接收位置不符，请从已收进度恢复回传。")
                if shutil.disk_usage(target.parent).free < len(data) + (32 << 20):
                    raise OSError("电脑空间不足，请释放空间后继续回传。")
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
                return out.tell()

    def _verify(self, capture, device):
        with self._change(capture) as data:
            slot = _slot(data, device)
            if slot["state"] in ("published", "verified"):
                return
            if not slot["files"] or slot["received"] != slot["total"]:
                raise ValueError("手机原片或时间记录尚未传完，请重新连接后继续回传。")
            slot.update(state="verifying", message="正在核对原片")
        folder = _folder(capture, device)
        for item in slot["files"]:
            file = paths.workspace_path(folder / item["name"])
            if recordings._digest(file) != item["sha256"]:
                # Retain the rejected transfer separately. The next offer starts
                # only this file from zero, leaving other files resumable.
                file.rename(file.with_name(f"{item['name']}.{uuid4().hex}.bad"))
                raise ValueError(f"{item['name']} 与手机原件不一致，请重新回传。")
        paths.workspace_path(folder / "raw_pts.jsonl")
        meta, report = capture_media.check_phone(folder, capture, device, events=slot.get("events", ()))
        requested = data["data"].get("configs", {}).get(device, {})
        if requested:
            if any(requested.get(k) != report[k] for k in ("width", "height")):
                report["warnings"].append("原片分辨率与请求不符，请重新核对镜头和校准。")
            fps = requested.get("fps")
            if report["fps"] and type(fps) is int and abs(report["fps"] - fps) > max(1, fps * .05):
                report["warnings"].append("实际平均帧率与请求值相差超过 5% 且大于 1 帧/秒，请核对录制模式。")
        with self._change(capture) as data:
            _slot(data, device).update(state="verified", message="已校验，正在保存",
                                       meta=meta, media=report)

    def finish(self, capture, device):
        """Runs in a background worker. No session lock is held during decode or encode."""
        _identifier(device)
        with _lock(capture, "publish", 600_000):
            try:
                self._verify(capture, device)
                self._publish(capture)
            except (ValueError, OSError, RuntimeError) as exc:
                with self._change(capture, mirror=True) as data:
                    slot = _slot(data, device)
                    data["error"] = str(exc)
                    if slot["state"] not in ("verified", "published"):
                        slot.update(state="error", message=str(exc))
                    elif slot["state"] == "verified":
                        slot["message"] = f"原片已校验，暂未保存到项目。{exc}"
                raise ValueError(str(exc)) from exc
        return self.status(capture)

    def retry(self, capture):
        """Reconcile an interrupted file verification or journalled publication."""
        data = self.status(capture)
        for device, slot in data["devices"].items():
            if device in data["data"].get("local", {}) and not slot["files"]:
                folder = _folder(capture, device)
                if (folder / "meta.json").is_file():
                    self.finish_local(capture, device)
                continue
            if slot["state"] != "published" and slot["files"] and slot["received"] == slot["total"]:
                self.finish(capture, device)
        return self.status(capture)

    def finish_local(self, capture, device):
        """Local writers already own the inbox files. Apply the same checks as an upload."""
        data = self.status(capture)
        slot = _slot(data, device)
        if device not in data["data"].get("local", {}):
            raise ValueError("该机位未登记为电脑采集。")
        if slot["state"] == "published":
            return data
        folder = _folder(capture, device)
        manifest = []
        for name in _LIMITS:
            file = paths.workspace_path(folder / name)
            manifest.append(dict(name=name, size=file.stat().st_size, sha256=recordings._digest(file)))
        self.offer(capture, device, manifest)
        with self._change(capture, mirror=True) as updated:
            row = _slot(updated, device)
            row.update(received=row["total"], message="电脑录像已封装，正在核对")
        return self.finish(capture, device)

    def import_files(self, capture, device, folder: Path):
        """Use the same digest and publication checks for a USB export."""
        folder = Path(folder)
        manifest = folder / "manifest.json"
        paths.reject_link(manifest)
        if manifest.stat().st_size > 65536:
            raise ValueError("手机导出清单过大，请选择本次拍摄的目录。")
        source = json.loads(manifest.read_bytes())
        if (not isinstance(source, dict) or source.get("capture") != _identifier(capture)
                or source.get("device") != _identifier(device)):
            raise ValueError("所选目录与本次拍摄或手机不符，请选择对应的手机导出目录。")
        files = _manifest(source.get("files"))
        for item in files:
            name = item["name"]
            path = folder / name
            paths.reject_link(path)
            if path.stat().st_size != item["size"]:
                raise ValueError(f"导出文件 {name} 不完整，请重新复制。")
        slot = _slot(self.status(capture), device)
        if slot["files"] and slot["files"] != files:
            self._restore_manifest(capture, device, folder, files)
        offsets = self.offer(capture, device, files)
        for item in files:
            name = item["name"]
            pos = offsets[name]
            path = folder / name
            with path.open("rb") as incoming:
                incoming.seek(pos)
                while block := incoming.read(1024 * 1024):
                    pos = self.write(capture, device, name, pos, block, hashlib.sha256(block).hexdigest())
        return self.finish(capture, device)

    def _restore_manifest(self, capture, device, folder, files):
        """A manual export can recover a malformed offer. Never replace accepted media."""
        meta = json.loads((folder / "meta.json").read_bytes())
        if (not isinstance(meta, dict) or meta.get("capture") != capture or meta.get("device") != device
                or any(recordings._digest(folder / f["name"]) != f["sha256"] for f in files)):
            raise ValueError("导出的原片或时间记录与清单不符，请重新复制手机导出目录。")
        with _lock(capture, "publish"), self._change(capture) as data:
            slot = _slot(data, device)
            if slot["state"] not in ("receiving", "error") or slot["media"]:
                raise ValueError("已有不同的已校验录像，请核对原片。原件已保留。")
            original = _folder(capture, device)
            held = original.with_name(f"{device}.{uuid4().hex}.incomplete")
            _save(original / "received-manifest.json", slot["files"])
            original.rename(held)
            slot.update(state="waiting", files=[], received=0, total=0)
            slot["events"].append(dict(host_ns=time.monotonic_ns(), kind="manual_recovery",
                                       previous=held.name))

    def _publish(self, capture):
        data = self.status(capture)
        ready = {key: row for key, row in data["devices"].items() if row["state"] == "verified"}
        w = _owner(data)
        analysis_run.recover_analysis(w)
        previous = _guard(w, data)
        if not ready:
            return
        existing = {row.camera for row in previous.recordings}
        def origin(device):
            kind = "电脑录像" if device in data["data"].get("local", {}) else "手机录像"
            return f"{kind} {capture[:8]} / {device[:8]}"
        missing = [recordings.Recording(_folder(capture, device) / "video.mp4", data["cameras"][device],
                                        origin(device), slot["files"][0]["sha256"])
                   for device, slot in ready.items() if data["cameras"][device] not in existing]
        if missing and recordings.protected(w, previous):
            raise ValueError("项目已有受保护的输入或结果，请核对后手动处理。")
        directory = self.evidence(w, capture)
        if _session(directory / "session.json", capture)["identity"] != data["identity"]:
            raise ValueError("拍摄记录与原项目不符，请核对原项目。")
        rows = sorted((*previous.recordings, *missing), key=lambda item: item.camera)
        draft = replace(previous, recordings=tuple(rows))
        reports = {}
        with tempfile.TemporaryDirectory(dir=_task(capture)) as tmp:
            stage = Path(tmp)
            if missing:
                # Reuse the local-import checks, including cross-take duplicate
                # detection, hashes, working-channel naming and conversion.
                recordings._prepare(stage, w.project_dir, draft, previous)
            active = stage if missing else w.project_dir
            if recordings.assess(draft).ready:
                for device, number in data["cameras"].items():
                    raw = _folder(capture, device) if device in ready else directory / device
                    timeline = paths.workspace_path(raw / "raw_pts.jsonl")
                    reports[device] = capture_media.inspect_clip(
                        active / "videos" / f"cam{number:02d}.mp4", stage / f"{device}.jsonl",
                        source=(timeline, data["devices"][device]["media"]))
            with analysis_run._exclusive(w) as runs:
                if _guard(w, data) != previous or (missing and recordings.protected(w, previous)):
                    raise ValueError("保存期间项目已改变，请重新核对原片。")
                if missing:
                    _commit(w, runs, stage, missing, bool(reports))
                current = _guard(w, data)
                for device, slot in ready.items():
                    target = paths.workspace_path(directory / device)
                    target.mkdir(exist_ok=True)
                    for item in slot["files"]:
                        if item["name"] != "video.mp4":
                            _copy_evidence(_folder(capture, device) / item["name"],
                                           target / item["name"], item["sha256"])
                    _copy_evidence(_folder(capture, device) / "raw_pts.jsonl", target / "raw_pts.jsonl")
                for device, report in reports.items():
                    _copy_evidence(stage / f"{device}.jsonl", directory / device / "working_pts.jsonl")
                    number = data["cameras"][device]
                    report["sha256"] = next(row.working_digest for row in current.recordings if row.camera == number)
                with self._change(capture) as updated:
                    updated["error"] = ""
                    for device in ready:
                        updated["devices"][device].update(state="published", message="已校验并保存")
                    for device, report in reports.items():
                        updated["devices"][device]["working"] = report
                        if not report["same_timeline"]:
                            updated["devices"][device]["media"]["warnings"].append(
                                "工作副本与原片的逐帧时间不完全对应，请使用原片核对时间。")
                    # Commit the portable copy before acknowledging the phone.
                    _save(directory / "session.json", updated)
        for device in ready:
            # Only dispose of staging copies we have verified in both places.
            for name in (*_LIMITS, "raw_pts.jsonl"):
                try:
                    paths.workspace_path(_folder(capture, device) / name).unlink(missing_ok=True)
                except OSError:
                    pass


def _copy_evidence(src, dst, digest=None):
    paths.workspace_path(src)
    paths.workspace_path(dst)
    expected = digest or recordings._digest(src)
    if dst.exists():
        if recordings._digest(dst) != expected:
            raise ValueError(f"已有不同的时间记录，已保留两份资料。请核对 {dst.name}。")
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / dst.name
        shutil.copyfile(src, staged)
        if recordings._digest(staged) != expected:
            raise ValueError("时间记录校验失败，已保留原件。请重新回传。")
        staged.rename(dst)


def _commit(w, runs, stage, missing, complete):
    """Journal only new inputs. Never retire existing originals or old results."""
    journal = runs / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = journal / "projects" / w.name
    incoming = [recordings.RAW / f"cam{row.camera:02d}.mp4" for row in missing]
    if complete:
        incoming.extend([recordings.RAW / ".imported", Path("videos")])
    journal.mkdir()
    try:
        for relative in (*incoming, recordings.RECORD):
            dest = paths.workspace_path(w.project_dir / relative)
            if relative != recordings.RECORD and dest.exists() and not (dest.is_dir() and not any(dest.iterdir())):
                raise ValueError(f"项目内有同名资料 {dest.name}，请核对后重试。")
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            (stage / relative).rename(target / relative)
        analysis_run._publish(w, journal, [w.project_dir / key for key in (*incoming, recordings.RECORD)])
    finally:
        if not (journal / "pending.json").exists():
            shutil.rmtree(paths.workspace_path(journal), ignore_errors=True)

"""Read only the board footage in a separate Pose2Sim process, never the project's calibration folder."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np


@dataclass(frozen=True)
class BoardSettings:
    kind: str
    corners: tuple[int, int]
    size_mm: float
    marker_bits: int

    def __post_init__(self):
        if self.kind not in {"chess", "charuco"} or self.marker_bits not in range(4, 8):
            raise ValueError("请核对标定板种类和编码。")
        if len(self.corners) != 2 or any(not isinstance(n, int) or not 3 <= n <= 30 for n in self.corners):
            raise ValueError("请填写内角点行列数，范围为 3 至 30。")
        if not math.isfinite(self.size_mm) or self.size_mm <= 0:
            raise ValueError("请填写实测方格边长，单位毫米。")


def board_clips(project: Path, videos: list[Path]) -> list[Path]:
    # Only import the normalized video. Pose2Sim can leave stale copies of
    # extracted images and image-point labels beside these files.
    folder = project / "calibration" / "intrinsics"
    clips = [folder / v.stem / f"{v.stem}_intrinsics.mp4" for v in videos]
    if not clips or not all(path.is_file() and path.resolve() == path for path in clips):
        raise ValueError("请先在「标定板与场景」按测试机位顺序导入每路的内参录像。")
    if {p for p in folder.glob("cam*/cam*_intrinsics.mp4")} != set(clips):
        raise ValueError("内参录像数量与测试机位不一致，请按相同机位顺序重新导入。")
    return clips


def _extract(clip: Path, destination: Path, size: list[int]):
    cap = cv2.VideoCapture(str(clip))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if frames < 10 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{clip.name} 的帧数不足或帧率无效。")
        # Roughly one sample per second. Bound scratch storage and work.
        indices = set(np.linspace(0, frames - 1, min(60, max(10, math.ceil(frames / fps))), dtype=int))
        destination.mkdir(parents=True)
        for n in range(frames):
            if not cap.grab():
                raise ValueError(f"{clip.name} 在第 {n} 帧读取失败。")
            if n not in indices:
                continue
            ok, frame = cap.retrieve()
            if not ok or list(frame.shape[1::-1]) != size:
                raise ValueError(f"{clip.name} 无法读取或与该机位的测试视频分辨率不同。")
            if not cv2.imwrite(str(destination / f"image_{n:08d}.png"), frame):
                raise ValueError("内参画面写入临时目录失败，请检查磁盘空间。")
    finally:
        cap.release()


def solve(job: Path):
    from Pose2Sim.calibration import calibrate_intrinsics

    request = json.loads((job / "board_input.json").read_text(encoding="utf-8"))
    setup = BoardSettings(**request["settings"])
    config = dict(
        board_type=setup.kind,
        corners_nb=list(setup.corners),
        square_size=setup.size_mm,
        marker_resolution=setup.marker_bits,
        show_detection_intrinsics=False,
    )
    names = [c["name"] for c in request["cameras"]]
    root = job / "board"
    for camera in request["cameras"]:
        name = camera["name"]
        print(f"[Kineo] {name} · 抽取标定板画面", flush=True)
        _extract(Path(camera["clip"]), root / "intrinsics" / name, camera["size"])
    print("[Kineo] Pose2Sim · 标定板内参", flush=True)
    errors, labels, sizes, distortions, matrices, _, _ = calibrate_intrinsics(
        root, config, save_debug_images=False
    )
    if list(labels) != names:
        raise ValueError("Pose2Sim 返回的机位与测试资料不一致。")
    observations = root / "Image_points.json"
    if not observations.exists():
        raise ValueError("未查到可用角点，请核对标定板参数和录像。")
    entries = json.loads(observations.read_text(encoding="utf-8"))["intrinsics"]
    result = {}
    for i, name in enumerate(names):
        rows = [e for e in entries if e["cam_name"] == name and e.get("image_points_2d")]
        if len(rows) < 10:
            raise ValueError(
                f"{name} 仅识别到 {len(rows)} 幅标定板。请提供至少 10 幅不同位置与倾角的清晰画面。"
            )
        if not np.array_equal(sizes[i], request["cameras"][i]["size"]):
            raise ValueError(f"{name} 的内参图像尺寸不匹配。")
        rms = float(errors[i])
        if matrices[i] is None or not math.isfinite(rms) or rms > 0.01 * np.linalg.norm(sizes[i]):
            raise ValueError(f"{name} 标定板识别或内参拟合失败，请检查角点数与画面覆盖。")
        centers = [np.array(e["image_points_2d"]).reshape(-1, 2).mean(axis=0) for e in rows]
        if np.linalg.norm(np.ptp(centers, axis=0)) < 0.03 * min(sizes[i]):
            raise ValueError(f"{name} 标定板位置变化不足，请移动并转动标定板，覆盖中心和四角。")
        result[name] = dict(
            matrix=np.asarray(matrices[i]).tolist(),
            distortions=np.asarray(distortions[i]).tolist(),
            frames=len(rows),
            rms_px=rms,
        )
    result = dict(pose2sim_version=version("pose2sim"), cameras=result)
    (job / "board_result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    working = Path(sys.argv[1]).resolve()
    os.chdir(working)
    solve(working)

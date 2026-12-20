"""Compatibility for image labels saved before Pose2Sim 0.10.50."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil


def upgrade_image_labels(calibration: Path) -> int:
    """Migrate only unambiguous filename-based labels. Native labels always win."""
    path = calibration / "Image_points.json"
    if not path.is_file():
        return 0
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    changed = 0
    for category in ("intrinsics", "extrinsics"):
        folder = calibration / category
        entries = data.get(category, [])
        occupied = {(e.get("cam_name"), e.get("img_name")) for e in entries}
        counts = Counter(e.get("cam_name") for e in entries)
        media = {}
        for file in folder.glob("*/*" if category == "intrinsics" else "*"):
            if file.is_file():
                media.setdefault(file.name, []).append(file)
        for entry in entries:
            name = entry.get("cam_name")
            matches = media.get(name, [])
            if "img_name" in entry or len(matches) != 1 or counts[name] != 1:
                continue
            xy, xyz = entry.get("image_points_2d"), entry.get("object_points_3d")
            if not xy or not xyz or len(xy) % 2 or len(xy) * 3 != len(xyz) * 2:
                continue
            file = matches[0]
            camera, image = (file.parent.name, name) if category == "intrinsics" else (file.stem, None)
            if (camera, image) in occupied:
                continue
            entry["cam_name"] = camera
            if image:
                entry["img_name"] = image
            occupied.add((camera, image))
            changed += 1
    if changed:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup = calibration / "_archive" / f"Image_points_{stamp}.json"
        backup.parent.mkdir(exist_ok=True)
        shutil.copy2(path, backup)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
    return changed

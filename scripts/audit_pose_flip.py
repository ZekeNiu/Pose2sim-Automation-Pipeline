"""Paired HALPE26 crop test. Use local COCO 2017 person annotations and licensed images."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose2sim_pipeline_gui.acceleration import enable_cuda
from pose2sim_pipeline_gui.live import LiveOptions, PoseEstimator
from pose2sim_pipeline_gui.pose_fusion import MirrorPose

# COCO's 17 published keypoint scales, in the same order as HALPE26's first 17.
# https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                   1.07, 1.07, .87, .87, .89, .89]) / 10


def scores(image_ids, visible, oks):
    """One paired observation per person. Resample whole images, including bystanders."""
    mask = visible.any(axis=1)
    if not mask.any():
        return None
    means = ((oks * visible[:, None]).sum(axis=-1)[mask] / visible.sum(axis=-1)[mask, None])
    delta = means[:, 1] - means[:, 0]
    ids, groups = np.unique(image_ids[mask], return_inverse=True)
    total = np.bincount(groups, weights=delta)
    sizes = np.bincount(groups)
    draws = np.random.default_rng(1127).integers(len(ids), size=(5000, len(ids)))
    diff = total[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(images=len(ids), people=len(delta), points=int(visible.sum()),
                mean_oks=means.mean(axis=0).tolist(),
                better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                paired_delta_ci95=np.percentile(diff, [2.5, 97.5]).tolist())


def run(annotations, folder):
    data = json.loads(annotations.read_bytes())
    names = {i["id"]: i["file_name"] for i in data["images"] if i["license"] == 4}
    people = defaultdict(list)
    for ann in data["annotations"]:
        if not ann["iscrowd"] and ann["num_keypoints"] and ann["image_id"] in names:
            people[ann["image_id"]].append(ann)
    if not people:
        raise ValueError("No eligible person annotations")
    enable_cuda()
    plain = PoseEstimator(LiveOptions(), lambda s: print(s, file=sys.stderr), large=True).model.pose_model
    models = plain, MirrorPose(plain)
    ids, flags, values = [], [], []
    for key in sorted(people):
        path = folder / Path(names[key]).name
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        for person in people[key]:
            x, y, w, h = person["bbox"]
            gt = np.array(person["keypoints"]).reshape(17, 3)
            response = []
            for model in models:
                pred, _ = model(image, bboxes=[[x, y, x + w, y + h]])
                distances = np.linalg.norm(pred[0, :17] - gt[:, :2], axis=1) / np.sqrt(person["area"])
                response.append(np.exp(-.5 * (distances / (2 * SIGMAS)) ** 2))
            ids.append(key)
            flags.append(gt[:, 2])
            values.append(response)
    v = np.asarray(flags)
    return {label: scores(np.asarray(ids), mask, np.asarray(values))
            for label, mask in (("all", v > 0), ("visible", v == 2), ("occluded", v == 1))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="person_keypoints_val2017.json")
    parser.add_argument("images", type=Path, help="Local val2017 folder")
    args = parser.parse_args()
    print(json.dumps(run(args.annotations, args.images), indent=2))

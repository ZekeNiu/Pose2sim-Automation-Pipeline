"""Paired OpenSim ScaleTool/IK sensitivity experiment on single-person Pose2Sim LSTM trials.

Run as a separate process with python -m scripts.compare_pelvis_ik. All generated
models and movements are experimental. Nothing is applied to a project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import toml
from lxml import etree as xml


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive(value, name):
    if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} needs an explicit positive scalar, found {value!r}")
    return float(value)


def _setups(k, target):
    source = k.get_opensim_setup_dir()
    control = target / "control_setup"
    variant = target / "variant_setup"
    if target.is_relative_to(source.resolve()):
        raise ValueError("Output must be outside the Pose2Sim setup")
    shutil.copytree(source, control)
    shutil.copytree(control, variant)
    path = k.get_scaling_setup("LSTM", variant)
    tree = xml.parse(str(path))
    if (
        tree.findtext(".//MarkerPlacer/apply") != "false"
        or tree.findtext(".//ModelScaler/output_scale_file") != "Unassigned"
    ):
        raise ValueError("Unexpected outputs enabled in scale setup")
    ik = xml.parse(str(k.get_IK_Setup("LSTM", control)))
    if Path(ik.findtext(".//results_directory")) != Path("."):
        raise ValueError("Expected IK output relative to its working directory")
    for axes in ("XY", "Z"):
        item = tree.find(f".//Measurement[@name='torso{axes}']//BodyScale[@name='sacrum']")
        parent = tree.find(f".//Measurement[@name='pelvis{axes}']/BodyScaleSet/objects")
        if item is None or parent is None or item.findtext("axes").split() != list(axes):
            raise ValueError("Unexpected LSTM scaling groups")
        parent.append(item)  # lxml moves the existing element, leaving all marker pairs unchanged.
    tree.write(str(path), encoding="utf-8", xml_declaration=True)
    return control, variant


def _inputs(k, src, config, setup):
    params = toml.load(config)
    project, cfg = params["project"], params["kinematics"]
    if (
        project.get("multi_person", False)
        or not cfg.get("use_augmentation", True)
        or cfg.get("use_simple_model", False)
    ):
        raise ValueError("Expected single-person, augmented markers, full model")
    trim = cfg.get("trimmed_extrema_percent", 50)
    options = {
        "right_left_symmetry": cfg.get("right_left_symmetry", True),
        "large_hip_knee_angles": cfg.get("large_hip_knee_angles", 90),
        "trimmed_extrema_percent": trim * 100 if 0 < trim <= 1 else trim,
        "subject_mass": _positive(project.get("participant_mass"), "participant_mass (kg)"),
    }
    q, _, times, markers, header = k.read_trc(src)
    metadata = dict(zip(header[1].split(), header[2].split()))
    if metadata.get("Units") != "m":
        # 0.10.51 reads raw coordinates without unit conversion before computing ratios.
        raise ValueError("Use Pose2Sim augmented TRC data with Units=m")
    scaling = xml.parse(str(k.get_scaling_setup("LSTM", setup))).getroot()
    missing = {n for pair in k.get_kpt_pairs_from_scaling(scaling) for n in pair} - set(markers)
    if missing or len(times) < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError(f"Invalid TRC timeline or missing scaling markers: {sorted(missing)}")
    value = project.get("participant_height", "auto")
    auto = str(value).lower() == "auto"
    if auto:
        value = float(
            k.compute_height(
                q,
                large_hip_knee_angles=options["large_hip_knee_angles"],
                trimmed_extrema_percent=options["trimmed_extrema_percent"],
            )
        )
    # Pose2Sim takes metres. ScaleTool 4.5.2 stores this number for information only.
    options["subject_height"] = _positive(value, "participant_height (m)")
    return options, ("TRC estimate" if auto else "Config.toml"), times.to_numpy()


def _stats(values):
    if not np.isfinite(values).all():
        raise ValueError("Non-finite IK result")
    return {
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _run(k, src, folder, setup, options, times, *, repeat_model=None):
    from pose2sim_pipeline_gui.mot import read_mot

    o = k.opensim
    folder.mkdir()
    trc = Path(shutil.copyfile(src, folder / src.name))
    model = trc.with_suffix(".osim")
    cwd = Path.cwd()
    os.chdir(folder)
    o.Logger.addFileSink(str(folder / "opensim_logs.txt"))
    try:
        if repeat_model is None:
            k.perform_scaling(trc, "LSTM", folder, setup, remove_scaling_setup=False, **options)
        else:
            shutil.copyfile(repeat_model, model)
        k.perform_IK(trc, folder, setup, "LSTM", remove_IK_setup=False)
    finally:
        o.Logger.removeFileSink()
        os.chdir(cwd)

    mot = read_mot(trc.with_suffix(".mot"))
    errors = o.TimeSeriesTable(str(folder / "_ik_marker_errors.sto"))
    if not mot.in_degrees or not np.isfinite(mot.frame.values).all() or _hash(src) != _hash(trc):
        raise ValueError("Invalid IK output or modified input")
    for actual in (mot.frame["time"], errors.getIndependentColumn()):
        np.testing.assert_allclose(actual, times, atol=1e-7, rtol=0)
    result = {
        "frames": len(times),
        "model_sha256": _hash(model),
        "marker_rms_mm": _stats(errors.getDependentColumn("marker_error_RMS").to_numpy() * 1000),
        "max_marker_mm": _stats(errors.getDependentColumn("marker_error_max").to_numpy() * 1000),
    }
    if repeat_model is None:
        tree = xml.parse(str(model))
        node = ".//CustomJoint[@name='L5_S1_IVDjnt']/frames/PhysicalOffsetFrame[@name='sacrum_offset']/translation"
        result["l5_parent_mm"] = (np.fromstring(tree.findtext(node), sep=" ").reshape(3) * 1000).tolist()
        result["model_mass_kg"] = sum(float(b.findtext("mass")) for b in tree.findall(".//Body"))
        scale = xml.parse(str(folder / (src.stem + "_scaling_setup.xml"))).getroot()[0]
        result["xml_height_raw"] = float(scale.findtext("height"))
        result["xml_mass_kg"] = float(scale.findtext("mass"))
        np.testing.assert_allclose(
            [result["xml_height_raw"], result["xml_mass_kg"], result["model_mass_kg"]],
            [options["subject_height"], options["subject_mass"], options["subject_mass"]],
            rtol=1e-8,
            atol=0,
        )
        result["factors"] = {
            item.findtext("segment"): list(map(float, item.findtext("scales").split()))
            for item in scale.findall(".//ScaleSet/objects/Scale")
        }
        for name, scale_vector in result["factors"].items():
            if len(scale_vector) != 3 or not np.isfinite(scale_vector).all() or min(scale_vector) <= 0:
                raise ValueError(f"Invalid scale factors for {name}")
    return result, mot.frame, model


def compare(k, source, target, setups, repeat):
    target.mkdir()
    control, variant = setups
    config = source.parents[1] / "Config.toml"
    config_hash = _hash(config)
    src = Path(shutil.copyfile(source, target / source.name))
    options, height_source, times = _inputs(k, src, config, control)
    before, a, reference = _run(k, src, target / "control", control, options, times)
    after, b, _ = _run(k, src, target / "variant", variant, options, times)
    x, y = before["factors"], after["factors"]
    if x.keys() != y.keys() or any(x[name] != y[name] for name in x if name != "sacrum"):
        raise ValueError("Non-sacrum scale factors changed")
    if x["sacrum"] != x["torso"] or y["sacrum"] != y["pelvis"]:
        raise ValueError("Sacrum scaling did not follow the intended reference")
    if not a.columns.equals(b.columns) or not a["time"].equals(b["time"]):
        raise ValueError("Paired IK motions differ in time or coordinate labels")
    model = k.opensim.Model(str(reference))
    rotation, translation, unclassified = {}, {}, {}
    for key in a.columns.drop("time"):
        motion_type = model.getCoordinateSet().get(key).getMotionType()
        diff = (a[key] - b[key]).abs().to_numpy()
        if motion_type == k.opensim.Coordinate.Rotational:
            rotation[key] = _stats(diff)
        elif motion_type == k.opensim.Coordinate.Translational:
            translation[key] = _stats(diff * 1000)
        else:
            # Coupled coordinates (e.g. knee_angle_r_beta) have no simple unit classification.
            unclassified[key] = _stats(diff)
    result = {
        "source": str(source),
        "trc_sha256": _hash(src),
        "config_sha256": config_hash,
        "settings": options,
        "height_source": height_source,
        "mass_source": "Config.toml",
        "control": before,
        "variant": after,
        "sacrum_scale_changed": x["sacrum"] != y["sacrum"],
        "l5_shift_mm": float(np.linalg.norm(np.array(before["l5_parent_mm"]) - after["l5_parent_mm"])),
        "absolute_coordinate_change_deg": rotation,
        "absolute_coordinate_change_mm": translation,
        "other_absolute_change_raw": unclassified,
    }
    if repeat:
        check, c, _ = _run(k, src, target / "repeat", control, options, times, repeat_model=reference)
        check["identical_coordinates"] = a.equals(c)
        result["repeat"] = check
    if _hash(source) != result["trc_sha256"] or _hash(config) != config_hash:
        raise ValueError("Input TRC or configuration changed during comparison")
    with (target / "comparison.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="Project pose-3d/*_LSTM.trc files")
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory outside input projects"
    )
    parser.add_argument(
        "--repeat", action="store_true", help="Also repeat control IK on its own scaled model"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    sources = [path.resolve(strict=True) for path in args.trials]
    for src in sources:
        if (
            src.parent.name != "pose-3d"
            or not src.name.endswith("_LSTM.trc")
            or output.is_relative_to(src.parents[1])
        ):
            parser.error(f"Expected pose-3d/*_LSTM.trc and a separate output tree: {src}")
    output.mkdir(parents=True, exist_ok=False)
    cwd = Path.cwd()
    os.chdir(output)  # Keep even the initial OpenSim log inside the experiment.
    try:
        from Pose2Sim import kinematics as k

        k.opensim.Logger.setLevelString("Info")
        k.opensim.Logger.removeFileSink()
        setups = _setups(k, output)
        report = {
            "pose2sim": version("pose2sim"),
            "opensim": k.opensim.GetVersion(),
            "kinematics_sha256": _hash(Path(k.__file__)),
            "trials": [],
        }
        for i, src in enumerate(sources, 1):
            case = compare(k, src, output / f"trial-{i:02d}", setups, args.repeat)
            report["trials"].append(case)
        with (output / "summary.json").open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()

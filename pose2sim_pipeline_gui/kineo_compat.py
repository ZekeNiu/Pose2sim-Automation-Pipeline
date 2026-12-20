"""Use the rectified projection matrices throughout Pose2Sim 0.10.51."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from importlib import import_module

from .environment import installed_pose2sim_version


@contextmanager
def rectified_reprojection(step: str, configs: list[dict]):
    """Keep residuals in the pixel coordinate system of the measurements.

    In 0.10.51 the outer functions already undistort both observations and P.
    Their inner solvers then project back into *distorted* pixels, comparing
    unlike coordinates. The person solver also counts the four elements of a
    homogeneous point as cameras. Both inner solvers already implement a
    reprojection branch using the supplied P directly. Select it only inside
    this stage's isolated CLI process, leaving the outer undistortion enabled.
    """
    stages = {"personAssociation": ("triangulate_comb", 4),
              "triangulation": ("triangulation_from_best_cameras", 0)}
    if (step not in stages or not any(c.get("triangulation", {}).get("undistort_points") for c in configs)
            or installed_pose2sim_version() != "0.10.51"):
        yield
        return

    module = import_module("Pose2Sim." + step)
    name, position = stages[step]
    original = getattr(module, name)

    @wraps(original)
    def project(*args, **kwargs):
        config = args[position] if len(args) > position else kwargs["config_dict"]
        settings = config.get("triangulation", {})
        if settings.get("undistort_points"):
            local = {**config, "triangulation": {**settings, "undistort_points": False}}
            if len(args) > position:
                args = (*args[:position], local, *args[position+1:])
            else:
                kwargs["config_dict"] = local
        return original(*args, **kwargs)

    print("Pose2Sim 0.10.51 使用去畸变后的投影矩阵核对像素误差。", flush=True)
    setattr(module, name, project)
    try:
        yield
    finally:
        setattr(module, name, original)

from types import SimpleNamespace
from itertools import permutations

import numpy as np
import pytest

from pose2sim_pipeline_gui import pose_fusion as fusion
from pose2sim_pipeline_gui.analysis_evidence import EffectiveSettings
from pose2sim_pipeline_gui.live_geometry import Camera, triangulate


class Model:
    to_openpose = False
    model_input_size = (288, 384)

    def preprocess(self, image, box):
        return image, box[:2], box[2:]

    def inference(self, crop):
        x = np.zeros((1, 26, 576))
        y = np.zeros((1, 26, 768))
        orig = crop[0, 0, 0] == 1
        # L wrist becomes R wrist, nose remains nose.
        x[0, 9 if orig else 10, 20 if orig else 555] = 1 if orig else .6
        y[0, 9 if orig else 10, 40] = 1
        x[0, 0, 100 if orig else 475] = 1
        return x, y

    def postprocess(self, output, center, scale):
        x, y = output
        return np.stack([x.argmax(-1), y.argmax(-1)], -1) + center, x.max(-1)


def test_flip_response_preserves_body_sides_midline_and_box_order():
    assert sorted(fusion._FLIP) == list(range(26))
    assert [fusion._FLIP[i] for i in fusion._FLIP] == list(range(26))
    image = np.zeros((10, 15, 3))
    image[:, 0] = 1
    predict = fusion.MirrorPose(Model())
    xy, scores = predict(image, [[0, 0, 70, 60], [3, 5, 77, 60]])
    assert xy[:, 9].tolist() == [[20, 40], [23, 45]]
    assert xy[0, 0, 0] == 100
    assert scores[:, 9] == pytest.approx([.8, .8])
    assert not scores[:, 10].any()
    assert image[0, 0, 0] == 1 and predict.usage.crops == 2


@pytest.mark.parametrize("corrupt", [True, False])
def test_stage_isolation_and_swallowed_model_errors(tmp_path, monkeypatch, corrupt):
    class BadModel(Model):
        def inference(self, crop):
            return np.zeros((1, 17, 576)), np.zeros((1, 17, 768))

    def setup(*args):
        return "body", lambda **kw: SimpleNamespace(pose_model=BadModel() if corrupt else Model()), "performance"

    module = SimpleNamespace(setup_model_class_mode=setup)
    monkeypatch.setattr(fusion, "installed_pose2sim_version", lambda: "0.10.51")
    monkeypatch.setattr(fusion, "import_module", lambda name: module)
    records = [EffectiveSettings({"project": {"project_dir": str(tmp_path / str(i))},
                                  "pose": {"pose_model": "HALPE_26", "mode": "performance",
                                           "mirror_pose": i != 1}}, False) for i in range(3)]

    def run():
        for i, r in enumerate(records):
            _, create, _ = module.setup_model_class_mode("HALPE_26", "performance", r.config)
            if i == 2:  # skipped by upstream because existing observations are reused
                continue
            model = create().pose_model
            assert isinstance(model, fusion.MirrorPose) == (i == 0)
            if i == 0:
                try:
                    model(np.ones((8, 12, 3)))
                except ValueError:
                    pass

    pipeline = SimpleNamespace(poseEstimation=run)
    if corrupt:
        with pytest.raises(ValueError, match="镜像融合失败"):
            fusion.run_pose_stage(pipeline, records)
    else:
        fusion.run_pose_stage(pipeline, records)
        assert records[0].pose_run["mirror_used"] and records[0].pose_run["crops"] == 1
        assert records[1].pose_run["mirror_used"] is False
        assert not records[2].pose_run["performed"]
    assert module.setup_model_class_mode is setup


def test_incompatible_pair_hypotheses_are_not_resolved_by_roundoff():
    cams = {i: Camera.from_table(dict(size=[160, 120], matrix=[[100., 0., 80.], [0., 100., 60.], [0., 0., 1.]],
                                    rotation=[0.] * 3, translation=[-i, 0., 0.], distortions=[0.] * 4))
            for i in range(4)}
    obs = {i: {"LWrist": (x, 70)} for i, x in enumerate((100, 80, 48, 40))}
    for order in permutations(range(3)):
        details = {}
        assert triangulate({i: cams[i] for i in order}, obs, 1., diagnostics=details) == ({}, None)
        assert "矛盾" in details["LWrist"]["reason"]
    details = {}
    points, _ = triangulate(cams, obs, 1., diagnostics=details)
    assert points["LWrist"] == pytest.approx((.5, 5., 1.))
    assert details["LWrist"]["views"] == [0, 1, 3]

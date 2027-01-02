"""Mirror fusion is opt-in and recorded only for newly processed observations."""
import json
import os
from pathlib import Path

import pytest

from pose2sim_pipeline_gui.analysis_evidence import EffectiveSettings
from pose2sim_pipeline_gui.config_adapter import config_text, merged_config, settings_from_config
from pose2sim_pipeline_gui.config_builder import build_config_dict
from pose2sim_pipeline_gui.models import PipelineSettings
from test_analysis_options import app, editor


@pytest.mark.parametrize("model", ["Body_with_feet", "HALPE_26"])
def test_opt_in_is_visible_only_during_supported_new_detection(tmp_path, app, editor, model):
    editor.params.show()
    assert editor.read().mirror_pose is False and not editor.mirror_pose.isVisible()
    editor.load(PipelineSettings("test", pose_model=model, speed_preset="accurate"))
    assert editor.mirror_pose.isVisible() and not editor.mirror_pose.isChecked()
    editor.mirror_pose.click()
    settings = editor.read()
    assert settings.mirror_pose and settings.pose_model == model
    cfg = build_config_dict(tmp_path, settings)
    assert cfg["pose"]["mode"] == "performance" and cfg["pose"]["mirror_pose"] is True
    assert "mirror_pose = true" in config_text(cfg)
    editor.load(settings_from_config("test", cfg))
    assert editor.mirror_pose.isChecked()
    editor.speed.setCurrentIndex(editor.speed.findData("balanced"))
    assert not editor.mirror_pose.isVisible() and not editor.read().mirror_pose
    assert merged_config(tmp_path, cfg, editor.read())["pose"]["mirror_pose"] is False
    editor.speed.setCurrentIndex(editor.speed.findData("accurate"))
    assert editor.mirror_pose.isVisible() and editor.mirror_pose.isChecked()
    editor.restore_recommendations("mirror_pose")
    assert not editor.read().mirror_pose
    editor.restore.click()
    assert editor.read().mirror_pose
    editor.set_analysis_context([], reviewed=True)
    assert not editor.mirror_pose.isVisible()
    editor.set_analysis_context([], synchronized=True)
    assert editor.mirror_pose.isVisible() and editor.read().mirror_pose
    editor.pose.setCurrentIndex(editor.pose.findData("Lower_body"))
    assert not editor.mirror_pose.isVisible() and not editor.read().mirror_pose


def test_mirror_key_does_not_migrate_unrelated_legacy_or_custom_configs(tmp_path, editor):
    cfg = build_config_dict(tmp_path, PipelineSettings("test"))
    cfg["pose"].pop("mirror_pose")
    editor.load(settings_from_config("test", cfg))
    editor.mass.setText("71")
    assert merged_config(tmp_path, cfg, editor.read())["pose"] == cfg["pose"]
    cfg["pose"].update(pose_model="custom_layout", mode="custom_detector", mirror_pose=True,
                       custom_hints={"left":"L"})
    editor.load(settings_from_config("test", cfg))
    editor.params.show()
    assert not editor.mirror_pose.isVisible()
    editor.mass.setText("72")
    assert merged_config(tmp_path,cfg,editor.read())["pose"] == cfg["pose"]
    editor.pose.setCurrentIndex(editor.pose.findData("Body_with_feet"))
    editor.speed.setCurrentIndex(editor.speed.findData("accurate"))
    assert editor.mirror_pose.isVisible() and not editor.mirror_pose.isChecked()
    assert merged_config(tmp_path, cfg, editor.read())["pose"]["mirror_pose"] is False


def test_effective_mirror_status_does_not_follow_a_stored_request_when_skipped(tmp_path):
    cfg = build_config_dict(tmp_path, PipelineSettings("test", speed_preset="accurate", mirror_pose=True))
    (tmp_path/"pose").mkdir()
    folder = tmp_path/"kinematics"
    folder.mkdir()
    actual = EffectiveSettings(cfg, False)
    actual.note_pose(True, crops=48, method="flip")
    actual.save()
    saved = json.loads((folder/"motionlab_analysis.json").read_bytes())
    assert saved["settings"]["mirror_pose"] is True
    assert saved["pose_estimation"]["crops"] == 48
    source = tmp_path/"pose/motionlab_inference.json"
    assert saved["pose_estimation"] == json.loads(source.read_bytes())
    carried = EffectiveSettings(cfg, True)
    carried.save()
    later = json.loads((folder/"motionlab_analysis.json").read_bytes())
    assert later["pose_estimation"] == dict(performed=False,mirror_requested=True)
    assert "mirror_pose" not in later["settings"]
    assert saved["pose_estimation"] == json.loads(source.read_bytes())
    cfg["pose"].update(mode="balanced")
    with pytest.raises(ValueError, match="镜像融合"):
        EffectiveSettings(cfg, False).note_pose(True, crops=10)


def test_mirror_layout_narrow_and_wide(app,editor):
    from pose2sim_pipeline_gui.lab_ui import style
    from PySide6.QtGui import QFontDatabase
    if dest := os.getenv("ML_MIRROR_RENDER"):
        for font in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+font)
        style(app)
    editor.params.show()
    editor.load(PipelineSettings("test", speed_preset="accurate", mirror_pose=True))
    for width in (735,1040):
        editor.params.resize(width,510)
        app.processEvents()
        assert editor.mirror_pose.isVisible()
        assert editor.mirror_pose.width() >= editor.mirror_pose.minimumSizeHint().width()
        assert editor.sync.mapTo(editor.params,editor.sync.rect().topLeft()).y() > (
            editor.mirror_pose.mapTo(editor.params,editor.mirror_pose.rect().bottomLeft()).y())
        if dest:
            editor.params.grab().save(str(Path(dest)/f"mirror-{width}.png"))

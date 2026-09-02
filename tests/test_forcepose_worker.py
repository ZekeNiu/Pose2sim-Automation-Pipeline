import subprocess

import pytest

from pose2sim_pipeline_gui.forcepose_runtime import FORCEPOSE_PYTHON
from pose2sim_pipeline_gui.paths import WORKSPACE_ROOT


@pytest.mark.skipif(not FORCEPOSE_PYTHON.is_file(), reason="Optional isolated ForcePose runtime not installed")
def test_window_center_alignment_and_official_flip_algorithm_in_isolated_runtime():
    result = subprocess.run([str(FORCEPOSE_PYTHON), str(WORKSPACE_ROOT / "scripts" / "verify_forcepose_windows.py")],
                            cwd=WORKSPACE_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no checkpoint used" in result.stdout

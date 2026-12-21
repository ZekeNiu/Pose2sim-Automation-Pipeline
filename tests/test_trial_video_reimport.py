"""Only a complete, unchanged list of the current trial's working videos is a no-op."""

import pytest

from pose2sim_pipeline_gui import paths, workspace
from pose2sim_pipeline_gui.video import VideoInfo


@pytest.fixture
def trial(tmp_path, monkeypatch):
    for module in (paths, workspace):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""),
            ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"),
            ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    monkeypatch.setattr(workspace, "inspect_video", lambda p: VideoInfo(p, width=1080, height=1920))

    def normalize(src, dst):
        dst.write_bytes(src.read_bytes() + b"-encoded")
        return VideoInfo(dst)

    monkeypatch.setattr(workspace, "normalize_video", normalize)
    return workspace.ProjectWorkspace("试次一")


def seed(trial, count=2):
    trial.create()
    paths = []
    for i in range(1, count + 1):
        name = f"cam{i:02d}.mp4"
        raw = trial.project_dir / "source/videos" / name
        raw.write_bytes(str(i).encode())
        active = trial.project_dir / "videos" / name
        active.write_bytes(raw.read_bytes() + b"-encoded")
        paths.append(active)
    return paths


@pytest.mark.parametrize("count", [1, 2, 12])
def test_same_trial_same_cameras_in_order_keep_originals_and_timestamps(trial, count):
    videos = seed(trial, count)
    (trial.project_dir / "source/videos/.imported").write_text("existing")

    def inventory():
        return {
            p: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in trial.project_dir.rglob("*") if p.is_file()
        }

    before = inventory()
    infos = trial.import_trial_videos(videos)
    assert [info.path for info in infos] == videos
    assert all(info.width == 1080 for info in infos)
    assert inventory() == before
    assert not (trial.project_dir / "source/_archive").exists()


@pytest.mark.parametrize("selection", [(1, 0), (0,), (0, 0)])
def test_reorder_subset_or_repeat_is_an_import(trial, selection):
    videos = seed(trial)
    files = [videos[i] for i in selection]
    expected = [p.read_bytes() for p in files]
    infos = trial.import_trial_videos(files)
    assert [i.path.read_bytes() for i in infos] == [b + b"-encoded" for b in expected]
    assert (trial.project_dir / "source/videos/.imported").exists()
    assert len(list((trial.project_dir / "source/_archive").glob("*/videos/cam01.mp4"))) == 1


def test_new_trial_accepts_other_trials_normalized_files(trial):
    videos = seed(trial)
    target = workspace.ProjectWorkspace("试次二")
    infos = target.import_trial_videos(videos)
    assert [i.path.read_bytes() for i in infos] == [p.read_bytes() + b"-encoded" for p in videos]
    assert (target.project_dir / "source/videos/.imported").exists()
    assert (trial.project_dir / "source/videos/cam01.mp4").read_bytes() == b"1"


@pytest.mark.parametrize("duplicate_names", [True, False])
def test_external_files_even_with_same_names_are_imported(trial, tmp_path, duplicate_names):
    videos = seed(trial)
    sources = []
    for index, current in enumerate(videos):
        source = tmp_path / str(index) / (videos[0].name if duplicate_names else current.name)
        source.parent.mkdir()
        source.write_bytes(b"new" + str(index).encode())
        sources.append(source)
    infos = trial.import_trial_videos(sources)
    assert [i.path.read_bytes() for i in infos] == [b"new0-encoded", b"new1-encoded"]
    assert (trial.project_dir / "source/videos/.imported").exists()

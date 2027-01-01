"""Camera reads are synthetic. The mux, full decode and project publication are real."""

import json
import time
from uuid import uuid4

import numpy as np
import pytest

from test_project_folders import isolated
from pose2sim_pipeline_gui.capture_store import CaptureStore
from pose2sim_pipeline_gui.realtime_capture import CameraSource, finish_clip, new_measurement, source_key


class Lens:
    def __init__(self, *args):
        self.i = 0
        self.closed = False

    def isOpened(self):
        return True

    def get(self, key):
        return 30.0

    def read(self):
        time.sleep(0.025)
        self.i += 1
        return True, np.full((120, 160, 3), self.i % 200, np.uint8)

    def release(self):
        self.closed = True


def wait(predicate):
    end = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_separate_lifetime_and_published_source(isolated):
    store = CaptureStore()
    w = new_measurement(["正面"])
    source = CameraSource("0", "电脑", opener=Lens)
    source.start()
    try:
        wait(lambda: source.latest)
        capture = uuid4().hex
        plan = {source.device: 1}
        store.begin(w, capture, plan, local=plan)
        source.arm(capture)
        wait(lambda: source.written >= 12 or source.error)
        assert not source.error
        clip = source.detach()
        count = source.written
        journal = finish_clip(clip, store)
        assert source.read_count > count
        slot = journal["devices"][source.device]
        assert slot["state"] == "published"
        assert slot["media"]["frames"] == count and not slot["media"]["clock_verified"]
        assert slot["meta"]["timeSource"] == "host_receive"
        rows = [
            json.loads(line)
            for line in (store.evidence(w, capture) / source.device / "frames.jsonl").read_text().splitlines()
        ]
        assert len(rows) == count
        assert np.all(np.diff([r["index"] for r in rows]) == 1)
        assert (w.project_dir / "source/videos/cam01.mp4").is_file()
        with pytest.raises(ValueError):
            new_measurement(["正面"], w)
    finally:
        source.detach()
        source.close()
        source.thread.join(1)
    assert not source.thread.is_alive()


def test_addresses_are_not_device_credentials():
    assert source_key("rtsp://secret:pass@a/1") == source_key("rtsp://a/1")
    with pytest.raises(ValueError):
        source_key("file://a/1")

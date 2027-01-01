"""Use the real TLS server and Kotlin wire/transfer code with a disposable in-memory sink."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread, Event

import cv2
import numpy as np
import segno

ANDROID = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANDROID.parent))
from pose2sim_pipeline_gui.capture_link import Link


class Sink:
    def __init__(self):
        self.parts = {}
        self.resumes = []
        self.done = False

    def offer(self, capture, device, files):
        assert capture == "e" * 32 and device == "d" * 32
        self.files = files
        for f in files:
            self.parts.setdefault(f["name"], bytearray())
        self.resumes.append(len(self.parts["video.mp4"]))
        return {key: len(data) for key, data in self.parts.items()}

    def write(self, capture, device, name, offset, data, digest):
        if len(self.resumes) == 1 and offset:
            raise ValueError("Simulated interrupted transfer")
        assert offset == len(self.parts[name])
        assert hashlib.sha256(data).hexdigest() == digest
        self.parts[name].extend(data)
        return len(self.parts[name])

    def finish(self, capture, device):
        for f in self.files:
            data = self.parts[f["name"]]
            assert len(data) == f["size"]
            assert hashlib.sha256(data).hexdigest() == f["sha256"]
        self.done = True


def run():
    with tempfile.TemporaryDirectory() as temp:
        sink = Sink()
        link = Link(sink, folder=Path(temp), port=0)
        link.open("127.0.0.1")
        try:
            assert link.started.wait(10) and not link.error, link.error
            invite = json.dumps(link.invite("192.168.0.2"), separators=(",", ":"))
            qr = segno.make(invite, micro=False)
            path = Path(temp) / "invite.bin"
            path.write_bytes(bytes(value for row in qr.matrix_iter(scale=max(1, 250 // qr.symbol_size()[0]))
                                   for value in row))
            image = np.zeros((64, 96, 3), np.uint8)
            image[:, :48, 1] = 230
            (Path(temp) / "preview.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
            seen, done = Event(), Event()
            def monitor():
                device = "d" * 32
                while not done.wait(.005):
                    if device in link.controls and device not in link.subscribed:
                        link.send(device, type="preview", enabled=True)
                    frame = link.frames.get(device)
                    if frame and frame[1:3] == (128323001, 32) and frame[3].shape == (96, 64, 3):
                        if frame[3][12, 10, 1] > 180 and frame[-1]["timeSource"] == "sensor_realtime":
                            seen.set()
                            link.send(device, type="stop", capture="e" * 32)
                            return
            watcher = Thread(target=monitor, daemon=True)
            watcher.start()
            subprocess.run(["gradle.bat", "-p", ANDROID, ":app:testDebugUnitTest",
                            "--tests", "*.WireTest.desktopInteroperability", "--rerun-tasks",
                            "--offline", "--console=plain"], check=True,
                           env=dict(os.environ, MOTIONLAB_TEST_INVITE=str(path)))
            done.set()
            watcher.join(1)
            assert seen.is_set(), "The desktop did not decode the authenticated Kotlin preview"
            assert sink.done and sink.resumes == [0, 512 * 1024]
            events = []
            while not link.events.empty():
                events.append(link.events.get()[0])
            assert {"paired", "online", "pong", "status", "received"} <= set(events), events
        finally:
            link.close()
            if link.thread:
                link.thread.join(5)
        print("Kotlin/Windows test passed: QR, TLS, pairing, binary preview, orientation, STOP, resume, SHA-256")


if __name__ == "__main__":
    run()

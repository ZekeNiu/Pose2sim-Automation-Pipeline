"""Loopback only: actual TLS, discovery, command channels and resumable file I/O."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import socket
import ssl
import struct
import time

import pytest

from pose2sim_pipeline_gui import trial_recordings as recordings, workspace
from pose2sim_pipeline_gui.capture_control import Coordinator
from pose2sim_pipeline_gui.capture_link import Link, MAX_CHUNK, pairing_offer, phone_endpoint
from pose2sim_pipeline_gui.capture_hotspot import Access
from pose2sim_pipeline_gui.capture_store import CaptureStore
from test_capture_store import CAMERAS, LEFT, RIGHT, digest, export, videos
from test_project_folders import isolated


def test_pairing_uses_only_supported_local_endpoints():
    for address in ("192.168.1.7", "10.2.3.4", "172.30.1.9", "169.254.4.4"):
        assert phone_endpoint(address)
    for address in ("0.0.0.0", "::1", "172.32.1.1", "192.0.2.1", "127.0.0.1", "invalid"):
        assert not phone_endpoint(address)


def test_only_transient_copy_carries_matching_wifi_invitation():
    access = Access("192.168.52.1", "MotionLab-TEST", "example-for-test")
    source = {"host": access.host}
    class FakeLink:
        def invite(self, host):
            assert host == source["host"]
            return source
    with pytest.raises(ValueError, match="网络已改变"):
        pairing_offer(FakeLink(), "10.0.0.1", access)
    assert pairing_offer(FakeLink(), access.host, access)["wifi"]["ssid"] == access.ssid
    assert "wifi" not in source and "wifi" not in pairing_offer(FakeLink(), access.host)


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI protects the controller key")
HOST = "127.0.0.1"
MODE = dict(width=128, height=96, fps=60, lens="main")


class Client:
    def __init__(self, stack, link, device, channel="control", token=None):
        credentials = {"token": token} if token else {"pair": link.invite(HOST)["pair"]}
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.load_verify_locations(cafile=str(link.folder / "controller.pem"))
        raw = stack.enter_context(socket.create_connection((HOST, link.port), timeout=30))
        self.sock = stack.enter_context(ctx.wrap_socket(raw, server_hostname="MotionLab"))
        assert digest(self.sock.getpeercert(binary_form=True)) == link.pin
        self.file = stack.enter_context(self.sock.makefile("rb"))
        self.send("hello", device=device, v=1, channel=channel, model="模拟手机", **credentials)
        self.token = self.read("welcome")["token"]
        assert not token or self.token == token

    def send(self, kind, **fields):
        self.sock.sendall(json.dumps(dict(type=kind, **fields)).encode() + b"\n")

    def read(self, expected):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            row = json.loads(self.file.readline())
            if row["type"] == "ping":
                now = time.perf_counter_ns()
                self.send("pong", t0=row["t0"], t1=now, t2=now)
                continue
            if row["type"] == "preview" and expected != "preview":
                continue
            assert row["type"] == expected, row
            return row
        pytest.fail(f"手机未收到 {expected} 指令")

    def status(self, state, capture=""):
        self.send("status", capture=capture, state=state, config=MODE, caps=[MODE])


def await_event(ctl, condition):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        ctl.poll()
        if condition():
            return
        time.sleep(.01)
    pytest.fail(f"未在预期时间内收到手机消息。{ctl.warning}")


def transfer(link, device, token, folder, capture, video):
    # An MP4 free box exercises a maximum-sized message without large fixture files.
    video += struct.pack(">I4s", MAX_CHUNK, b"free") + bytes(MAX_CHUNK - 8)
    files = export(folder, device, video, capture=capture)
    for attempt in range(2):
        with ExitStack() as stack:
            phone = Client(stack, link, device, "transfer", token)
            phone.send("offer", capture=capture, files=files)
            offsets = phone.read("resume")["offsets"]
            assert offsets["video.mp4"] == attempt * MAX_CHUNK
            for item in files:
                name = item["name"]
                offset = offsets[name]
                block = (folder / name).read_bytes()[offset:offset + MAX_CHUNK]
                phone.send("chunk", name=name, offset=offset, data=base64.b64encode(block).decode(),
                           sha256=digest(block))
                assert phone.read("ack")["offset"] == offset + len(block)
                if not attempt:
                    break  # Abruptly drop the transfer channel after the first acknowledged chunk.
            if attempt:
                phone.send("finish")
                assert phone.read("received")["capture"] == capture


def test_tls_discovery_control_disconnect_and_resumable_transfers(tmp_path, videos):
    pytest.importorskip("cryptography")
    w = workspace.ProjectWorkspace("双机网络测试")
    w.create()
    recordings.save_sheet(w, recordings.TrialSheet(("左", "右")))
    store = CaptureStore()
    link = Link(store, folder=tmp_path / "keys", port=0)
    ctl = Coordinator(store, link)
    link.open(HOST)
    try:
        assert link.started.wait(10) and link.loop, link.error
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as discovery:
            discovery.settimeout(5)
            discovery.sendto(b"MOTIONLAB/1", (HOST, link.port))
            assert json.loads(discovery.recv(4096)) == link.endpoint(HOST)
        with ExitStack() as stack:
            left = Client(stack, link, LEFT)
            right = Client(stack, link, RIGHT)
            left.status("idle")
            right.status("idle")
            await_event(ctl, lambda: all(ctl.phone(d).online for d in CAMERAS))
            assert not link.pair
            ctl.prepare(w, CAMERAS, {d: MODE for d in CAMERAS})
            capture = ctl.active["id"]
            for phone in (left, right):
                assert phone.read("prepare")["capture"] == capture
                phone.status("ready", capture)
            await_event(ctl, lambda: all(ctl.ready(d) for d in CAMERAS))
            ctl.start(w)
            for phone in (left, right):
                assert phone.read("start")["capture"] == capture
                phone.status("recording", capture)
            await_event(ctl, lambda: len(ctl.active["recorded"]) == 2)
            right.sock.shutdown(socket.SHUT_RDWR)
            await_event(ctl, lambda: not ctl.phone(RIGHT).online)
            ctl.stop()
            assert left.read("stop")["capture"] == capture
            left.status("saved", capture)
            await_event(ctl, lambda: LEFT in ctl.active["terminal"])
            assert ctl.started and RIGHT not in ctl.active["terminal"]
            right = Client(stack, link, RIGHT, token=right.token)
            right.status("recording", capture)
            await_event(ctl, lambda: ctl.phone(RIGHT).online)
            assert right.read("stop")["capture"] == capture
            right.status("saved", capture)
            await_event(ctl, lambda: not ctl.active)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(transfer, link, d, phone.token, tmp_path / d, capture, videos[d])
                    for d, phone in [(LEFT, left), (RIGHT, right)]]
            for job in jobs:
                job.result()
    finally:
        ctl.shutdown()
        ctl.archive.shutdown(wait=True)
        link.thread.join(10)
    assert not link.thread.is_alive()
    result = CaptureStore().list_for(w)[0]
    assert all(slot["state"] == "published" for slot in result["devices"].values())
    assert "offline" in [e["kind"] for e in result["devices"][RIGHT]["events"]]
    assert recordings.inspect_sheet(w.project_dir, recordings.read_sheet(w.project_dir), verify=True).complete

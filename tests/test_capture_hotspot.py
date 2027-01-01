"""Control-pipe tests with no live radio, OS hotspot or Windows profile changes."""
import io
import queue
import subprocess
import time

import pytest

from pose2sim_pipeline_gui import capture_hotspot as network


class Responses:
    def __init__(self):
        self.queue = queue.Queue()

    def __iter__(self):
        return iter(self.queue.get, None)

    def close(self):
        self.queue.put(None)


class Publisher:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = Responses()
        self.killed = False
        self.stuck = False

    def emit(self, line):
        self.stdout.queue.put(line)

    def wait(self, timeout):
        assert self.stdin.closed
        if self.stuck and not self.killed:
            raise subprocess.TimeoutExpired("hotspot", timeout)
        self.stdout.close()
        return 0

    def kill(self):
        self.killed = True


@pytest.fixture
def session(monkeypatch):
    children = []

    def launch():
        children.append(Publisher())
        return children[-1]

    monkeypatch.setattr(network, "_launch", launch)
    ap = network.Hotspot()
    try:
        yield ap, children
    finally:
        ap.close()


def wait(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.01)


def begin(ap, children):
    index = len(children)
    ap.start()
    wait(lambda: len(children) > index and children[-1].stdin.tell())
    return children[-1]


def test_network_only_on_request_and_each_session_has_its_own_key(session):
    ap, children = session
    assert ap.state == "idle" and ap.access is None and not children
    first = begin(ap, children)
    ap.start()
    assert ap.state == "starting" and len(children) == 1 and ap.access is None
    first.emit("ready 172.26.40.1")
    wait(lambda: ap.state == "ready")
    saved = ap.access
    assert saved.host == "172.26.40.1"
    assert first.stdin.getvalue().splitlines() == [saved.ssid, saved.passphrase]
    assert saved.ssid.startswith("MotionLab-") and 8 <= len(saved.passphrase) <= 63
    assert saved.passphrase not in repr(saved) + network._HELPER
    ap.start()
    assert len(children) == 1
    ap.stop()
    assert ap.access is None
    wait(lambda: ap.state == "idle")
    assert first.stdin.closed and not first.killed
    second = begin(ap, children)
    second.emit("ready 10.23.17.1")
    wait(lambda: ap.state == "ready")
    assert ap.access.passphrase != saved.passphrase and ap.access.ssid != saved.ssid
    ap.close()
    assert ap.state == "idle" and ap.access is None and second.stdin.closed


@pytest.mark.parametrize("line", ["busy", "no-address", "unavailable", "ready 127.0.0.1",
                                  "ready 169.254.0.1", "ready 8.8.8.8", "ready malformed", None])
def test_no_credentials_on_conflict_or_bad_address(session, line):
    ap, children = session
    proc = begin(ap, children)
    proc.emit(line)
    wait(lambda: ap.state == "error")
    assert ap.access is None and ap.error and proc.stdin.closed
    assert line != "busy" or "移动热点" in ap.error


def test_drop_after_success_revokes_access_without_printing_child_output(session):
    ap, children = session
    proc = begin(ap, children)
    proc.emit("ready 192.168.150.1")
    wait(lambda: ap.state == "ready")
    password = ap.access.passphrase
    proc.emit("diagnostics " + password)
    wait(lambda: ap.state == "error")
    assert ap.access is None and "手机" in ap.error and password not in ap.error
    assert proc.stdin.closed


def test_cancellation_and_timeout_cleanup(session):
    ap, children = session
    proc = begin(ap, children)
    proc.stuck = True
    ap.stop()
    proc.emit("ready 192.168.1.1")
    wait(lambda: ap.state == "idle")
    assert ap.access is None and proc.stdin.closed and proc.killed
    ap.timeout = .2
    proc = begin(ap, children)
    wait(lambda: ap.state == "error")
    assert "超时" in ap.error and proc.stdin.closed and not proc.killed


def test_helper_unavailable_is_recoverable(monkeypatch):
    def unavailable():
        raise OSError("secret diagnostic")

    monkeypatch.setattr(network, "_launch", unavailable)
    ap = network.Hotspot()
    ap.start()
    wait(lambda: ap.state == "error")
    assert ap.error and "secret" not in ap.error and ap.access is None
    ap.close()
    assert ap.state == "idle" and not ap.error

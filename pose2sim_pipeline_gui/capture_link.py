"""Local capture protocol v1. No sockets are opened until the operator enables capture."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
from queue import SimpleQueue
import re
import secrets
import socket
import ssl
import threading
import time

from . import capture_preview, paths

PORT = 49382
ID = re.compile(r"[a-f0-9]{32}")
MAX_CHUNK = 512 * 1024


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix("." + secrets.token_hex(8) + ".tmp")
    try:
        with part.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _protect(data, *, decrypt=False):
    """DPAPI binds the local TLS key to the current Windows user."""
    if os.name != "nt":
        raise OSError("请在 Windows 上配置采集服务。")
    import ctypes as c
    from ctypes.wintypes import DWORD

    class Blob(c.Structure):
        _fields_ = [("size", DWORD), ("ptr", c.c_void_p)]

    buf = c.create_string_buffer(data)
    result = Blob()
    func = c.windll.crypt32.CryptUnprotectData if decrypt else c.windll.crypt32.CryptProtectData
    if not func(c.byref(Blob(len(data), c.addressof(buf))), None, None, None, None, 1, c.byref(result)):
        raise OSError("当前 Windows 帐户无法访问配对密钥。")
    try:
        return c.string_at(result.ptr, result.size)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(result.ptr))


def _context(folder: Path):
    from datetime import datetime, timedelta, timezone
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as fmt
    from cryptography.hazmat.primitives.asymmetric import ec

    folder.mkdir(parents=True, exist_ok=True)
    pem = folder / "controller.pem"
    secret = folder / "key.dpapi"
    if not pem.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "MotionLab")])
        now = datetime.now(timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
                .not_valid_after(now + timedelta(days=3650))
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .sign(key, hashes.SHA256()))
        password = secrets.token_hex(32).encode()
        body = key.private_bytes(fmt.Encoding.PEM, fmt.PrivateFormat.PKCS8, fmt.BestAvailableEncryption(password))
        with secret.open("xb") as stream:
            stream.write(_protect(password))
        with pem.open("xb") as stream:
            stream.write(cert.public_bytes(fmt.Encoding.PEM) + body)
    cert = x509.load_pem_x509_certificate(pem.read_bytes())
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(pem), password=_protect(secret.read_bytes(), decrypt=True))
    return ctx, cert.fingerprint(hashes.SHA256()).hex()


def _wire(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _local(address):
    ip = ipaddress.ip_address(address)
    return ip.is_private and not ip.is_unspecified and not ip.is_multicast


_PHONE_NETWORKS = tuple(ipaddress.ip_network(n) for n in
                        ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16"))


def phone_endpoint(address):
    """Match the Android endpoint parser, including link-local IPv4."""
    try:
        ip = ipaddress.IPv4Address(address)
    except (TypeError, ValueError):
        return False
    return any(ip in network for network in _PHONE_NETWORKS)


def pairing_offer(link, address, access=None):
    """Build a short-lived invitation independently of its delivery channel."""
    if access is not None and access.host != address:
        raise ValueError("采集网络已改变，请刷新配对码。")
    offer = dict(link.invite(address))
    if access is not None:
        offer["wifi"] = dict(ssid=access.ssid, passphrase=access.passphrase)
    return offer


class _Discovery(asyncio.DatagramProtocol):
    def __init__(self, link):
        self.link = link

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        if data == b"MOTIONLAB/1" and _local(addr[0]):
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                try:
                    route.connect(addr)
                    host = route.getsockname()[0]
                except OSError:
                    return
            self.transport.sendto(_wire(self.link.endpoint(host)).strip(), addr)


class Link:
    def __init__(self, store, folder=None, port=PORT):
        self.store = store
        self.folder = folder or Path(os.getenv("LOCALAPPDATA", Path.home())) / "MotionLab" / "capture"
        self.port = port
        self.events = SimpleQueue()
        self.images = {}
        self.frames = {}
        self.media = {}
        self.media_sessions = {}
        self.subscribed = set()
        self.controls = {}
        self.transfers = {}
        self.lock = threading.RLock()
        self.thread = self.loop = None
        self.pair = self.pin = ""
        self.expiry = 0
        self.error = ""
        self.started = threading.Event()
        self.peers = {}
        file = self.folder / "devices.json"
        if file.exists():
            self.peers = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(self.peers, dict):
                raise ValueError("配对记录异常，请核对本机采集设置。")

    def open(self, bind="0.0.0.0"):
        if self.thread and self.thread.is_alive():
            return
        self.error = ""
        self.started.clear()
        self.thread = threading.Thread(target=self._run, args=(bind,), name="MotionLab LAN", daemon=True)
        self.thread.start()

    def _run(self, bind):
        try:
            asyncio.run(self._serve(bind))
        except (OSError, ValueError, ImportError) as exc:
            self.error = f"未能启用手机连接，请检查端口 {self.port} 和安装组件。{exc}"
        finally:
            self.loop = None
            self.started.set()

    async def _serve(self, bind):
        context, self.pin = _context(self.folder)
        self.upload_gate = asyncio.Semaphore(2)
        self.done = asyncio.Event()
        server = await asyncio.start_server(self._client, bind, self.port, ssl=context,
                                            ssl_handshake_timeout=6, limit=750000, family=socket.AF_INET)
        async with server:
            self.port = server.sockets[0].getsockname()[1]
            loop = asyncio.get_running_loop()
            try:
                discovery, _ = await loop.create_datagram_endpoint(lambda: _Discovery(self), local_addr=(bind, self.port))
            except OSError:
                discovery = None
                self.events.put(("warning", "", "自动发现不可用，请在同一局域网内扫码连接。"))
            self.loop = loop
            self.started.set()
            try:
                await self.done.wait()
            finally:
                if discovery:
                    discovery.close()
                for writer in (*self.controls.values(), *self.transfers.values(), *self.media.values()):
                    writer.close()
                self.frames.clear()
                self.images.clear()
                self.subscribed.clear()

    def close(self):
        self.cancel_pairing()
        if self.loop:
            self.loop.call_soon_threadsafe(self.done.set)
        elif self.thread and self.thread.is_alive():
            self.started.wait(3)
            if self.loop:
                self.loop.call_soon_threadsafe(self.done.set)

    def endpoint(self, host):
        return dict(v=1, host=host, port=self.port, pin=self.pin)

    def invite(self, host):
        if not self.loop:
            raise ValueError(self.error or "正在启用手机连接，请稍候。")
        with self.lock:
            self.pair = secrets.token_hex(16)
            self.expiry = time.monotonic() + 120
            return dict(self.endpoint(host), pair=self.pair)

    def cancel_pairing(self):
        with self.lock:
            self.pair = ""

    def devices(self):
        with self.lock:
            return {d: {k: v for k, v in data.items() if k != "digest"} for d, data in self.peers.items()}

    def forget(self, device):
        with self.lock:
            remaining = {k: v for k, v in self.peers.items() if k != device}
            atomic_json(self.folder / "devices.json", remaining)
            self.peers = remaining
        if self.loop:
            self.loop.call_soon_threadsafe(self._drop, device)

    def _drop(self, d):
        for table in (self.controls, self.transfers, self.media):
            if d in table:
                table[d].close()

    def _authenticate(self, hello):
        d = hello.get("device")
        if (hello.get("type") != "hello" or hello.get("v") != 1 or not isinstance(d, str)
                or not ID.fullmatch(d) or hello.get("channel") not in ("control", "transfer", "media")):
            raise ValueError("设备标识或协议版本不符。")
        with self.lock:
            peer = self.peers.get(d, {})
            pair = hello.get("pair")
            if pair and self.pair and time.monotonic() < self.expiry and hello["channel"] == "control":
                if not isinstance(pair, str) or not hmac.compare_digest(pair, self.pair):
                    raise ValueError("请重新扫描配对码。")
                token = secrets.token_hex(32)
                entry = {k: str(hello.get(k, ""))[:64] for k in ("name", "model", "os")}
                entry["digest"] = hashlib.sha256(token.encode()).hexdigest()
                updated = dict(self.peers, **{d: entry})
                atomic_json(self.folder / "devices.json", updated)
                self.peers = updated
                self.pair = ""
                self._drop(d)
                self.events.put(("paired", d, {}))
            else:
                token = hello.get("token")
                if not isinstance(token, str) or not token or not hmac.compare_digest(
                        peer.get("digest", ""), hashlib.sha256(token.encode()).hexdigest()):
                    raise ValueError("配对已失效，请重新扫码。")
            if hello["channel"] == "media":
                session = self.media_sessions.get(d)
                if not session or hello.get("session") != session or d not in self.subscribed:
                    raise ValueError("监看会话已结束。")
            return d, token

    def send(self, device, **message):
        if self.loop:
            if message.get("type") == "preview":
                self.loop.call_soon_threadsafe(self._subscribe, device, bool(message.get("enabled")))
            self.loop.call_soon_threadsafe(self._send, device, _wire(message))

    def _subscribe(self, device, enabled):
        if enabled:
            self.subscribed.add(device)
        else:
            self.subscribed.discard(device)
            old = self.media.pop(device, None)
            if old:
                old.close()
            self.images.pop(device, None)
            self.frames.pop(device, None)

    def _send(self, d, payload):
        writer = self.controls.get(d)
        if writer and not writer.is_closing():
            writer.write(payload)

    @staticmethod
    async def _read(reader, seconds):
        line = await asyncio.wait_for(reader.readline(), seconds)
        if not line:
            raise EOFError()
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError("无法读取采集消息。")
        return data

    async def _client(self, reader, writer):
        d = None
        table = self.controls
        try:
            if not _local(writer.get_extra_info("peername")[0]):
                return
            hello = await self._read(reader, 6)
            d, token = self._authenticate(hello)
            if hello["channel"] == "transfer":
                table = self.transfers
            elif hello["channel"] == "media":
                table = self.media
            if d in table:
                table[d].close()
            table[d] = writer
            reply = dict(type="welcome", token=token)
            if table is self.controls:
                self._subscribe(d, False)
                self.media_sessions[d] = secrets.token_hex(16)
                reply.update(media=1, session=self.media_sessions[d])
            writer.write(_wire(reply))
            if table is self.transfers:
                async with self.upload_gate:
                    await self._transfer(d, reader, writer)
            elif table is self.media:
                await capture_preview.receive(self, d, reader, writer)
            else:
                self.events.put(("online", d, {}))
                await self._control(d, reader, writer)
        except (EOFError, ConnectionError, asyncio.TimeoutError, ssl.SSLError):
            pass
        except Exception as exc:
            message = str(exc)[:300] if d and isinstance(exc, (ValueError, OSError)) else "连接失败，请核对配对和应用版本。"
            if d:
                self.events.put(("warning", d, message))
            if not writer.is_closing():
                writer.write(_wire(dict(type="error", message=message)))
        finally:
            if d and table.get(d) is writer:
                del table[d]
                if table is self.controls:
                    self._subscribe(d, False)
                    self.media_sessions.pop(d, None)
                    self.events.put(("offline", d, {}))
            writer.close()

    async def _control(self, d, reader, writer):
        async def ping():
            while not writer.is_closing():
                writer.write(_wire(dict(type="ping", t0=time.perf_counter_ns())))
                await writer.drain()
                await asyncio.sleep(.32)

        timer = asyncio.create_task(ping())
        try:
            while not writer.is_closing():
                msg = await self._read(reader, 6)
                if self.controls.get(d) is not writer:
                    break
                kind = msg.get("type")
                if kind == "preview":
                    jpeg = base64.b64decode(msg["jpeg"], validate=True)
                    if len(jpeg) <= 350000 and d in self.subscribed and d not in self.media:
                        self.images[d] = (time.monotonic(), jpeg)
                elif kind in ("status", "pong"):
                    msg["_host"] = time.perf_counter_ns()
                    self.events.put((kind, d, msg))
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

    async def _transfer(self, d, reader, writer):
        capture = ""
        while not writer.is_closing():
            msg = await self._read(reader, 180)
            if self.transfers.get(d) is not writer:
                return
            kind = msg.get("type")
            if kind == "offer" and not capture:
                capture = msg["capture"]
                if not isinstance(capture, str) or not ID.fullmatch(capture):
                    raise ValueError("无法核对本次拍摄。")
                offsets = await asyncio.to_thread(self.store.offer, capture, d, msg["files"])
                reply = dict(type="resume", offsets=offsets)
            elif kind == "chunk" and capture:
                chunk = base64.b64decode(msg["data"], validate=True)
                if not 0 < len(chunk) <= MAX_CHUNK:
                    raise ValueError("传输块大小异常。")
                n = await asyncio.to_thread(self.store.write, capture, d, msg["name"], msg["offset"],
                                            chunk, msg["sha256"])
                # Never occupy the entire link while cameras are active. The phone
                # still pauses its own pending uploads at the next prepare command.
                if self.subscribed:
                    await asyncio.sleep(len(chunk) / 2_000_000)
                reply = dict(type="ack", offset=n)
            elif kind == "finish" and capture:
                await asyncio.to_thread(self.store.finish, capture, d)
                reply = dict(type="received", capture=capture)
                self.events.put(("received", d, capture))
                capture = ""
            else:
                raise ValueError("请从录像清单重新开始回传。")
            writer.write(_wire(reply))
            await writer.drain()

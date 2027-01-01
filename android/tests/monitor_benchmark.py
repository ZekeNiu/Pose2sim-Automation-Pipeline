"""Isolated Windows loopback with synthetic, pre-encoded video. No cameras or external ICE."""

import argparse
import asyncio
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from threading import Thread
import socket
import ssl
import struct
import sys
import tempfile
import time

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pose2sim_pipeline_gui.capture_link import Link

HOST = "127.0.0.1"
RATE = 30
SIZE = 640, 360


def video(count, name):
    """Produce counted test cards, a changing texture and a moving landmark."""
    w, h = SIZE
    if name != "jpeg":
        codec = av.CodecContext.create("libx264" if name == "avc" else "libx265", "w")
        codec.width, codec.height = SIZE
        codec.pix_fmt = "yuv420p"
        codec.time_base = Fraction(1, RATE)
        codec.framerate = Fraction(RATE, 1)
        codec.bit_rate = 1_400_000
        codec.gop_size = RATE
        codec.max_b_frames = 0
        codec.options = {"preset": "ultrafast", "tune": "zerolatency"}
        if name == "hevc":
            codec.options = dict(
                codec.options,
                **{"x265-params": "log-level=error:open-gop=0:repeat-headers=1:pools=2:frame-threads=1"},
            )
    rng = np.random.default_rng(66)
    backdrop = rng.integers(50, 180, (h, w, 3), np.uint8)
    backdrop = cv2.GaussianBlur(backdrop, (5, 5), 1)
    for i in range(count):
        image = np.roll(backdrop, i * 3, axis=1)
        cv2.circle(image, (int(i * 10 % w), h // 2), 58, (0, 240, 30), -1)
        cv2.putText(image, str(i), (45, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 230, 60), 3)
        if name == "jpeg":
            yield True, cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()
        else:
            f = av.VideoFrame.from_ndarray(image, format="bgr24")
            f.pts = i
            for packet in codec.encode(f):
                yield packet.is_keyframe, bytes(packet)
    if name != "jpeg":
        for packet in codec.encode(None):
            yield packet.is_keyframe, bytes(packet)


def stats(delays, frames):
    values = np.asarray(delays) * 1000
    return dict(
        sent=len(frames),
        observed=len(values),
        payload_mbps=round(sum(len(x) for _, x in frames) * 8 * RATE / len(frames) / 1e6, 3),
        mean_ms=round(float(values.mean()), 3) if delays else None,
        delay_ms=dict(zip(("p50", "p95", "max"), np.round(np.percentile(values, [50, 95, 100]), 3).tolist()))
        if delays
        else {},
    )


def channel(stack, link, device, **hello):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.load_verify_locations(cafile=str(link.folder / "controller.pem"))
    raw = stack.enter_context(socket.create_connection((HOST, link.port), timeout=10))
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn = stack.enter_context(ctx.wrap_socket(raw, server_hostname="MotionLab"))
    assert hashlib.sha256(conn.getpeercert(binary_form=True)).hexdigest() == link.pin
    stream = stack.enter_context(conn.makefile("rb"))
    conn.sendall((json.dumps(dict(type="hello", device=device, v=1, **hello)) + "\n").encode())
    reply = json.loads(stream.readline())
    assert reply.get("type") == "welcome"
    if hello["channel"] == "control":

        def respond():
            try:
                for line in stream:
                    obj = json.loads(line)
                    if obj.get("type") == "ping":
                        reply = dict(
                            type="pong", t0=obj["t0"], t1=time.perf_counter_ns(), t2=time.perf_counter_ns()
                        )
                        conn.sendall((json.dumps(reply) + "\n").encode())
            except (OSError, ValueError):
                pass

        thread = Thread(target=respond, daemon=True)
        thread.start()
        stack.callback(thread.join, 1)
    return conn, reply


def tls(link, stack, count, name, frames):
    phones = {}
    for i in range(count):
        d = f"{i + 1:032x}"
        _, paired = channel(stack, link, d, channel="control", pair=link.invite(HOST)["pair"])
        link.send(d, type="preview", enabled=True)
        for _ in range(100):
            if d in link.subscribed:
                break
            time.sleep(0.002)
        media, _ = channel(stack, link, d, channel="media", token=paired["token"], session=paired["session"])
        phones[d] = media
    times = {d: [] for d in phones}
    delays = {d: [] for d in phones}
    last = {d: -1 for d in phones}
    try:
        import psutil

        process = psutil.Process()
    except ImportError:
        process = None
    target = start = time.perf_counter()
    cpu = time.process_time()
    memory = []
    i = 0
    while (now := time.perf_counter()) < target + 0.25:
        if i < len(frames) and now >= target:
            # A camera cannot submit a burst of already missed frames after a process stall.
            target = max(target + 1 / RATE, now + 0.8 / RATE)
            key, data = frames[i]
            hdr = json.dumps(
                dict(
                    codec=name,
                    sequence=i,
                    frame=i,
                    session=1,
                    key=key,
                    rotation=0,
                    width=SIZE[0],
                    height=SIZE[1],
                    sensor_ns=1000000000 + i * 33333333,
                    timeSource="sensor_realtime",
                    matched=True,
                )
            ).encode()
            packet = struct.pack(">II", len(hdr), len(data)) + hdr + data
            for d, media in phones.items():
                times[d].append(time.perf_counter())
                media.sendall(packet)
            i += 1
            if process is not None and (i == 1 or not i % RATE):
                memory.append(round(process.memory_info().rss / 1048576, 2))
        for d in phones:
            frame = link.frames.get(d)
            if frame and frame[2] > last[d]:
                assert frame[3].shape == (SIZE[1], SIZE[0], 3)
                last[d] = frame[2]
                delays[d].append(time.perf_counter() - times[d][frame[2]])
        time.sleep(0.001)
    return dict(
        cpu_core_equivalent=round((time.process_time() - cpu) / (time.perf_counter() - start), 3),
        process_rss_mib=memory,
        result=[
            dict(
                stats(values, frames),
                duration_s=round(times[d][-1] - times[d][0], 3),
                last_decoder={
                    k: link.frames.get(d, ({},))[-1].get(k) for k in ("received", "decoded", "decoder_skips")
                },
            )
            for d, values in delays.items()
        ],
    )


async def rtc(frames):
    import aioice.ice
    import aiortc

    # Keep testing entirely on the loopback adapter. No discovery, STUN, TURN or external candidate.
    import unittest.mock

    a, b = [aiortc.RTCPeerConnection(aiortc.RTCConfiguration(iceServers=[])) for _ in range(2)]
    times, delays = [], []
    accepted = asyncio.Future()

    class Source(aiortc.MediaStreamTrack):
        kind = "video"

        async def recv(self):
            i = len(times)
            if i == len(frames):
                await asyncio.sleep(1)
                raise aiortc.MediaStreamError
            p = av.Packet(frames[i][1])
            p.pts = p.dts = i * 3000
            p.time_base = Fraction(1, 90000)
            if times:
                await asyncio.sleep(max(0, max(times[0] + i / RATE, times[-1] + 0.8 / RATE) - time.perf_counter()))
            times.append(time.perf_counter())
            return p

    @b.on("track")
    def track(t):
        accepted.set_result(t)

    async def run():
        sender = a.addTransceiver(Source(), direction="sendonly")
        options = [
            c for c in aiortc.RTCRtpSender.getCapabilities("video").codecs if c.mimeType.lower() == "video/h264"
        ]
        sender.setCodecPreferences(options)
        await a.setLocalDescription(await a.createOffer())
        await b.setRemoteDescription(a.localDescription)
        await b.setLocalDescription(await b.createAnswer())
        await a.setRemoteDescription(b.localDescription)
        receiver = await accepted
        while True:
            try:
                frame = await asyncio.wait_for(receiver.recv(), 2.0 if not delays else 0.8)
            except (asyncio.TimeoutError, aiortc.MediaStreamError):
                break
            idx = round(frame.pts * frame.time_base * RATE)
            data = frame.to_ndarray(format="bgr24")
            assert data.shape == (SIZE[1], SIZE[0], 3) and idx < len(times)
            delays.append(time.perf_counter() - times[idx])

    with unittest.mock.patch.object(aioice.ice, "get_host_addresses", return_value=[HOST]):
        try:
            await asyncio.wait_for(run(), 15 + len(frames) / RATE)
        finally:
            await asyncio.gather(a.close(), b.close())
    return stats(delays, frames)


def benchmark(count, compare, codecs, views):
    yield dict(
        method="pre-encoded bytes to BGR observed, loopback only",
        av=av.__version__,
        resolution=SIZE,
        fps=RATE,
        frames=count,
    )
    for name in codecs:
        frames = list(video(count, name))
        assert len(frames) == count
        for n in views:
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                link = Link(None, Path(tmp), 0)
                link.open(HOST)
                try:
                    assert link.started.wait(8) and not link.error
                    result = tls(link, stack, n, name, frames)
                    yield dict(protocol="TLS", codec=name, views=n, **result)
                finally:
                    link.close()
                    link.thread.join(5)
        if compare and name == "avc":
            yield dict(protocol="WebRTC", codec=name, views=1, result=asyncio.run(rtc(frames)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--codecs", nargs="+", choices=("avc", "hevc", "jpeg"), default=["avc", "hevc", "jpeg"])
    parser.add_argument("--views", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--webrtc", action="store_true", help="requires a separate aiortc test installation")
    args = parser.parse_args()
    for item in benchmark(args.frames, args.webrtc, args.codecs, args.views):
        print(json.dumps(item), flush=True)

"""Bounded, authenticated Android preview. Only complete access units cross this channel."""

from __future__ import annotations

import asyncio
from collections import deque
import json
import struct
import time


async def read_frame(reader):
    # The JSON header is separate from the byte payload. Never allocate from unchecked lengths.
    size, payload = struct.unpack(">II", await reader.readexactly(8))
    if not 2 <= size <= 8192 or not 1 <= payload <= 1048576:
        raise ValueError("手机预览帧大小异常。")
    header = json.loads(await reader.readexactly(size))
    if (
        not isinstance(header, dict)
        or header.get("codec") not in ("jpeg", "avc", "hevc")
        or header.get("rotation") not in (0, 90, 180, 270)
        or any(type(header.get(k)) is not int or not 0 < header[k] <= 4096 for k in ("width", "height"))
        or header["width"] * header["height"] > 4096 * 2160
        or any(
            type(header.get(k)) is not int or not 0 <= header[k] < 2**63 for k in ("session", "sequence", "frame")
        )
    ):
        raise ValueError("手机预览帧参数无效。")
    data = await reader.readexactly(payload)
    return time.monotonic(), header, data


class Decoder:
    """Keep dependencies in order. A missing inter frame invalidates the GOP, never the take."""

    def __init__(self):
        self.key = None
        self.codec = None
        self.sequence = None

    def decode(self, packet):
        import cv2

        received, meta, data = packet
        name = meta["codec"]
        if name == "jpeg":
            import numpy as np

            self.codec = None
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        else:
            import av

            key = (name, meta["session"], meta["width"], meta["height"])
            if self.key != key or self.sequence != meta["sequence"]:
                self.codec = None
            if self.codec is None:
                if meta.get("key") is not True:
                    return None
                self.codec = av.CodecContext.create("h264" if name == "avc" else "hevc", "r")
                self.codec.thread_count = 1  # extra frame threads add delay
                self.codec.options = {"flags": "low_delay", "err_detect": "explode"}
                self.key = key
            self.sequence = meta["sequence"] + 1
            pkt = av.Packet(data)
            pkt.pts = pkt.dts = meta["sequence"]
            frames = self.codec.decode(pkt)
            if len(frames) != 1 or frames[0].is_corrupt or frames[0].pts != pkt.pts:
                self.codec = None
                return None
            image = frames[0].to_ndarray(format="bgr24")
        if image is None or image.shape[:2] != (meta["height"], meta["width"]):
            raise ValueError("手机预览尺寸与设备回报不一致。")
        rotation = meta["rotation"]
        if rotation:
            image = cv2.rotate(
                image,
                {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotation],
            )
        if meta.get("mirror") is True:
            image = cv2.flip(image, 1)
        sensor = meta.get("sensor_ns")
        if type(sensor) is not int or not 0 < sensor < 2**63:
            sensor = None
        if sensor is None or meta.get("timeSource") != "sensor_realtime" or not meta.get("matched"):
            meta["timeSource"] = "unknown"
        return received, sensor, meta["frame"], image, meta


async def receive(link, device, reader, writer):
    """Discard lagging video instead of delaying control packets, time probes or recording."""
    pending = deque()
    available = asyncio.Event()
    times = deque()
    dropped = decoded = received = errors = 0
    last_sync = 0.0

    def valid():
        return link.media.get(device) is writer and not writer.is_closing()

    def resync():
        nonlocal last_sync
        if time.monotonic() - last_sync > 0.35:
            last_sync = time.monotonic()
            link.send(device, type="syncPreview", jpeg=errors >= 3)

    async def decode():
        nonlocal dropped, decoded, errors
        decoder = Decoder()
        while valid():
            await available.wait()
            available.clear()
            while pending and valid():
                packet = pending.popleft()
                begin = time.monotonic()
                try:
                    frame = await asyncio.to_thread(decoder.decode, packet)
                except Exception:
                    decoder = Decoder()
                    frame = None
                    errors += 1
                if not valid():
                    return
                if frame is None:
                    dropped += 1
                    if packet[1].get("key") and packet[1]["codec"] != "jpeg":
                        errors += 1
                    resync()
                    continue
                decoded += 1
                errors = 0
                now = time.monotonic()
                meta = frame[-1]
                times.append(now)
                while len(times) > 1 and times[0] < now - 2:
                    times.popleft()
                meta.update(
                    received=received,
                    decoded=decoded,
                    decoder_skips=dropped,
                    decode_ms=round((now - begin) * 1000, 3),
                    decode_fps=(len(times) - 1) / (now - times[0]) if now > times[0] else 0.0,
                )
                if device in link.subscribed and now - packet[0] < 0.3:
                    link.frames[device] = frame
                    link.images[device] = (frame[0], frame[3])

    task = asyncio.create_task(decode())
    try:
        while valid():
            packet = await asyncio.wait_for(read_frame(reader), 10)
            if task.done():
                await task
                break
            received += 1
            if device not in link.subscribed:
                continue
            if pending and (
                packet[1]["codec"] == "jpeg"
                or packet[1].get("key")
                or len(pending) >= 3
                or packet[0] - pending[0][0] > 0.09
            ):
                dropped += len(pending)
                pending.clear()
            pending.append(packet)
            available.set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

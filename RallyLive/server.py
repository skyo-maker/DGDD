"""Single-player test service. Only expose through an authenticated SSH tunnel."""
import argparse
import asyncio
import contextlib
import hmac
import json
import os
from pathlib import Path
import struct

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "2073600"
import cv2
import numpy as np

from rally3d.geometry import calibrate, CalibrationError
from stream import LiveTrack, load_model


async def receive(reader, limit=400000):
    async def packet():
        size, = struct.unpack(">I", await reader.readexactly(4))
        if not 0 < size <= limit:
            raise ValueError("packet size")
        return await reader.readexactly(size)
    return await asyncio.wait_for(packet(), 12)


async def send(writer, data):
    body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    writer.write(struct.pack(">I", len(body)) + body)
    await asyncio.wait_for(writer.drain(), 4)


def decode(jpeg):
    if not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("JPEG required")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or not (200 <= image.shape[0] <= 1080 and 320 <= image.shape[1] <= 1920):
        raise ValueError("invalid photo")
    return image


def setup(jpeg, corners):
    image = decode(jpeg)
    if corners is not None:
        coords = np.asarray(corners, dtype=float)
        if coords.shape != (4, 2) or not np.all((0 <= coords) & (coords <= 1)):
            raise CalibrationError("请重新选择四角")
        corners = coords * [image.shape[1], image.shape[0]]
    return calibrate([image], corners=corners)


def process(track, packet):
    if len(packet) <= 12:
        raise ValueError("invalid frame")
    seq, stamp = struct.unpack_from(">Iq", packet)
    return track.push(seq, stamp, decode(packet[12:]))


async def frames(reader, writer, track):
    # Keep only the newest complete frame while the GPU and geometry worker are busy.
    queue = asyncio.Queue(maxsize=1)

    async def consume():
        while True:
            packet = await queue.get()
            if packet == b"END":
                await send(writer, await asyncio.to_thread(track.watch.finish))
                return
            result = await asyncio.to_thread(process, track, packet)
            await send(writer, result)

    async def produce():
        while True:
            packet = await receive(reader)
            if packet == b"END":
                # Preserve the last queued image and let the consumer finish the response.
                await queue.put(packet)
                await asyncio.Future()
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(packet)

    tasks = [asyncio.create_task(job()) for job in (produce, consume)]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        track.watch.close()


class Service:
    def __init__(self, infer, key):
        self.infer = infer
        self.key = key
        self.slot = asyncio.Lock()

    async def client(self, reader, writer):
        try:
            hello = json.loads(await receive(reader, 2048))
            if (not isinstance(hello, dict) or hello.get("v") != 1 or
                    not hmac.compare_digest(str(hello.get("key", "")).encode(), self.key.encode())):
                return
            if self.slot.locked():
                await send(writer, {"error": "busy"})
                return
            async with self.slot:
                await send(writer, {"ready": True, "watch": 2})
                try:
                    jpeg = await receive(reader)
                    camera = await asyncio.to_thread(setup, jpeg, hello.get("corners"))
                except (CalibrationError, ValueError, cv2.error):
                    await send(writer, {"error": "corners"})
                    return
                await send(writer, {"corners": camera.corners.round(2).tolist(),
                                    "source": camera.source})
                await frames(reader, writer, LiveTrack(camera, self.infer))
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, ValueError, cv2.error):
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18443)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    key = Path("stream.key").read_text(encoding="ascii").strip()
    if len(key) != 48:
        raise ValueError("missing app pairing key")
    service = Service(load_model(args.cpu), key)
    listener = await asyncio.start_server(service.client, "127.0.0.1", args.port)
    print("READY", args.port, "CPU" if args.cpu else "CUDA", flush=True)
    async with listener:
        await listener.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())

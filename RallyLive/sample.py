"""Build an optional real video demo and replay it over the same USB-tunnel protocol."""
import argparse
import gzip
import json
from pathlib import Path
import socket
import statistics
import struct
import threading
import time


def build(source):
    import cv2
    import numpy as np
    demo = json.load(gzip.open(source/"rally3d/examples/wtt-side.json.gz"))
    video = cv2.VideoCapture(str(source/demo["input"]["source"]["path"]))
    assert video.isOpened()
    out = Path("assets")
    out.mkdir(exist_ok=True)
    corners = np.asarray(demo["replay"]["calibration"]["corners"]) / [1920,1080]
    (out/"side.json").write_text(json.dumps(corners.tolist()))
    n = 0
    with (out/"side.mjpg").open("wb") as f:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frame = cv2.resize(frame, (640,360), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            assert ok
            f.write(struct.pack(">I", len(buf)))
            f.write(buf)
            n += 1
    video.release()
    assert n == 221
    print(n, "frames")


def packet(data):
    return struct.pack(">I", len(data)) + data


def read(f):
    n = f.read(4)
    if not n:
        return None
    return f.read(struct.unpack(">I", n)[0])


def play(auto, port):
    frames = []
    with open("assets/side.mjpg","rb") as f:
        while data := read(f):
            frames.append(data)
    hello = dict(key=Path("stream.key").read_text().strip(), v=1)
    if not auto:
        hello["corners"] = json.loads(Path("assets/side.json").read_text())
    with socket.create_connection(("127.0.0.1",port),timeout=12) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY,1)
        f = sock.makefile("rb")
        sock.sendall(packet(json.dumps(hello).encode()))
        assert json.loads(read(f))["ready"]
        clock = time.perf_counter
        start = clock()
        sock.sendall(packet(frames[0]))
        camera = json.loads(read(f))
        print(camera, "calibration ms", round((clock()-start)*1000),flush=True)
        if "error" in camera:
            return
        results = []
        events = {}
        ack = -1
        complete = threading.Event()
        def responses():
            nonlocal ack
            while data := read(f):
                result = json.loads(data)
                for event in result.get("events", []):
                    events[event["id"]] = event
                if result.get("final"):
                    complete.set()
                    return
                ack = result["ack"]
                if "seq" in result:
                    assert result["stamp"] % 40 == 0
                    result["delay"] = round((clock()-start)*1000-result["stamp"])
                    results.append(result)
        start = clock()
        threading.Thread(target=responses,daemon=True).start()
        sent = 0
        for i, jpeg in enumerate(frames):
            time.sleep(max(0,start+.04*i-clock()))
            if sent-ack <= 5 or i == len(frames)-1:
                sock.sendall(packet(struct.pack(">Iq", sent,i*40)+jpeg))
                sent += 1
        sock.sendall(packet(b"END"))
        assert complete.wait(6), "missing final statistics"
        assert not any(e["pending"] for e in events.values())
        speeds = [e["flight"]["speed_kmh"] for e in events.values() if e["flight"]]
        print("contacts",len(events),"speeds",len(speeds),"km/h", [round(v,1) for v in speeds])

        print(f"frames={len(frames)} sent={sent} results={len(results)} " +
              f"seen={sum(bool(r['uv']) for r in results)} XYZ={sum(r['current'] for r in results)}")
        if not results: return
        for metric in ("delay","serverMs"):
            values = sorted(r[metric] for r in results)
            print(metric,"median",statistics.median(values),"p95",values[int(.95*len(values))],
                  "max", max(values))
        print("peak hits in window", max(len(r["hits"]) for r in results))
        assert any(r["current"] for r in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--auto", action="store_true")
    p.add_argument("--port", type=int, default=18443)
    args = p.parse_args()
    if args.source:
        build(args.source)
    else:
        play(args.auto, args.port)

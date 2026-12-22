"""Fixed-camera online tracking for the Android companion. All state is per connection."""
from collections import deque
import time

import cv2
import numpy as np

from participant.pingpang.participant.ball_detector import BallDetector
from rally3d.geometry.camera import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH
from rally3d.geometry.presentation import present_ball
from rally3d.tracking.ball import DEFAULT_MODEL
from rally3d.tracking.events import detect_bounces
from live_watch import Measurements


def load_model(cpu=False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    target = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
    model = ort.InferenceSession(str(DEFAULT_MODEL), sess_options=opts, providers=[target])
    if target not in model.get_providers():
        raise RuntimeError(f"{target} unavailable. Fix CUDA libraries or select --cpu explicitly.")
    name = model.get_inputs()[0].name

    def infer(tensor):
        return model.run(None, {name: tensor})[0]

    infer(np.zeros((1, 9, 288, 512), np.float32))
    return infer


class LiveTrack:
    """Process the middle output of a 3-frame network, then revise the recent trail."""
    def __init__(self, camera, infer):
        self.camera = camera
        self.detector = BallDetector(infer, DEFAULT_MODEL)
        self.rows = deque(maxlen=40)
        self.contacts = []
        self.pending = None
        self.watch = Measurements(camera)

    def push(self, seq, stamp, bgr):
        start = time.perf_counter()
        if bgr.shape[:2] != (self.camera.height, self.camera.width):
            raise ValueError("frame size changed")
        if self.pending:
            if seq <= self.pending[0] or stamp <= self.pending[1]:
                raise ValueError("timestamps must increase")
            if stamp - self.pending[1] > 140:
                self.watch.cut()
                self.detector.reset()
                self.rows.clear()
                self.contacts.clear()
                self.pending = None
        tensor = self.detector.build_input(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        previous, self.pending = self.pending, (seq, stamp)
        if previous is None:
            return dict(ack=seq, warmup=True)
        point = self.detector.infer_input(tensor, self.camera.width, self.camera.height)
        result = self.append(*previous, point)
        result.update(ack=seq, serverMs=round((time.perf_counter()-start)*1000, 1))
        return result

    def append(self, seq, stamp, point):
        u, v, conf = (point["x"], point["y"], point["conf"]) if point else (None, None, 0.)
        t = stamp / 1000
        row = dict(frame=seq, t=t, u=u, v=v, confidence=conf, source="detector" if point else "missing",
                   reference_to_image=[[1, 0, 0], [0, 1, 0]], x=None, y=None, z=None, quality="unavailable")
        self.rows.append(row)
        while self.rows[0]["t"] < t-1.0:
            self.rows.popleft()
        rows = list(self.rows)
        self.contacts = [e for e in self.contacts if e["t"] >= rows[0]["t"]]
        self.find_contacts(rows[-11:])
        present_ball(rows, self.camera, self.contacts)
        trail = []
        for sample in rows:
            p = sample["display"]
            if p:
                trail.append([p["x"], p["y"], p["z"], p["run"], p["kind"] == "bridge",
                              round(sample["t"]*1000)])
        changes = self.watch.add(row, self.contacts)
        return dict(seq=seq, stamp=stamp, uv=[u, v] if point else None,
                    events=changes, shot=self.watch.shot, elapsed=round((t-self.watch.origin)*1000),
                    trail=trail, current=bool(row["display"]), phase=row["phase"],
                    hits=[[round(float(e["x"]), 4), round(float(e["y"]), 4)] for e in self.contacts])

    def find_contacts(self, rows):
        if len(rows) < 5:
            return
        c = self.camera
        points = [dict(x=s["u"], y=s["v"], confidence=s["confidence"])
                  if s["u"] is not None else None for s in rows]
        events = detect_bounces(points, [s["t"] for s in rows], c.width, c.height, c.corners)
        for hit in events:
            x, y, _ = c.intersect([hit["x"], hit["y"]], z=BALL_RADIUS)
            if not (abs(x) <= HALF_WIDTH+.02 and abs(y) <= HALF_LENGTH+.02):
                continue
            event = dict(frame=rows[hit["frame"]]["frame"], t=hit["time"], x=x, y=y,
                         u=hit["x"], v=hit["y"], source="trajectory", support=hit["support"])
            sibling = next((e for e in self.contacts if abs(e["t"]-event["t"]) < .115), None)
            if sibling is None:
                self.contacts.append(event)
            elif not sibling.get("submitted") and sibling["support"] <= event["support"]:
                sibling.update(event)
        self.contacts.sort(key=lambda e: e["t"])

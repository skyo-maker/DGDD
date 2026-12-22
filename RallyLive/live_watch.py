"""Bounded, asynchronous measurement of individual bounce-constrained raw flights."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import logging

from rally3d.geometry.flight import reconstruct
from rally3d.watch import measure_flight


def estimate(camera, rows, anchors, event):
    # Include neighbours so the offline solver can trim the flight at racket turns.
    fit = reconstruct(camera, rows, anchors)
    for seg in fit["segments"]:
        if seg["contact_frame"] != event["frame"]:
            continue
        points = [p for p in fit["samples"] if p["segment"] == seg["id"]]
        speed = measure_flight(points)["speed_kmh"]
        if speed is not None:
            return dict(speed_kmh=speed, shot=event["shot"], segment=str(event["id"]),
                        **{k: seg[k] for k in ("contact_frame", "start_frame", "end_frame", "quality")})
    return None


class Measurements:
    def __init__(self, camera):
        self.camera = camera
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flight")
        self.jobs = deque()
        self.history = deque(maxlen=120)
        self.anchors = deque()
        self.origin = None
        self.shot = self.index = 0
        self.updates = {}

    def publish(self, anchor, flight=None, pending=True):
        event = dict(id=anchor["id"], type="bounce", shot=self.shot, frame=anchor["frame"],
                     t=anchor["t"]-self.origin, source=anchor["source"],
                     x=float(anchor["x"]), y=float(anchor["y"]), pending=pending, flight=flight)
        self.updates[event["id"]] = event
        return event

    def add(self, row, hits):
        t = row["t"]
        if self.origin is None:
            self.origin = t
        self.history.append({k: row[k] for k in ("frame","t","u","v","confidence")})
        while self.history[0]["t"] < t-2:
            self.history.popleft()
        for hit in hits:
            if "id" not in hit:
                self.index += 1
                hit["id"] = self.index
                self.anchors.append(hit)
            if not hit.get("submitted") and hit.get("published") != hit["t"]:
                self.publish(hit)
                hit["published"] = hit["t"]
        self.schedule(t)
        while self.anchors and self.anchors[0]["t"] < t-1.8:
            self.anchors.popleft()
        return self.drain()

    def schedule(self, t):
        for i, anchor in enumerate(self.anchors):
            if anchor.get("submitted") or t-anchor["t"] < .64:
                continue
            anchor["submitted"] = True
            if len(self.jobs) >= 8:
                self.publish(anchor, pending=False)
                continue
            event = self.publish(anchor)
            neighbours = [dict(e) for e in list(self.anchors)[max(0,i-1):i+2]]
            job = self.pool.submit(estimate, self.camera, list(self.history), neighbours, event)
            self.jobs.append((job, event))

    def drain(self, wait=False):
        while self.jobs and (wait or self.jobs[0][0].done()):
            job, event = self.jobs.popleft()
            try:
                event["flight"] = job.result()
            except Exception:
                logging.exception("Flight estimate failed")
            event["pending"] = False
            self.updates[event["id"]] = event
        changes = list(self.updates.values())
        self.updates.clear()
        return changes

    def cut(self):
        self.schedule(float("inf"))
        self.history.clear()
        self.anchors.clear()
        self.shot += 1

    def finish(self):
        self.schedule(float("inf"))
        return dict(final=True, events=self.drain(wait=True))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

"""Three-window ONNX heatmap fusion with conservative temporal outlier rejection."""

from collections import defaultdict
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import numpy as np

from participant.pingpang.participant.ball_detector import BallDetector


DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2] / "participant/pingpang/participant/weights/ball.onnx"
)


@dataclass(frozen=True)
class Vote:
    x: float
    y: float
    confidence: float
    weight: float
    windows: int


def _fuse(windows):
    """Cluster in the detector's 1920×1080 reference plane; one vote per window."""
    peaks = [(ch, p) for ch, found in windows for p in found if p[2] > .55]
    votes = []
    for _, anchor in peaks:
        nearby = {}
        for channel, point in peaks:
            distance = hypot(anchor[0] - point[0], anchor[1] - point[1])
            if distance < 22 and (channel not in nearby or distance < nearby[channel][0]):
                nearby[channel] = distance, point
        weights = [(1.5 if ch == 1 else 1.) * p[2] for ch, (_, p) in nearby.items()]
        coords = np.array([p[:2] for _, p in nearby.values()])
        x, y = np.average(coords, axis=0, weights=weights)
        votes.append(Vote(float(x), float(y), max(p[2] for _, p in nearby.values()),
                          sum(weights), len(nearby)))
    distinct = []
    for vote in sorted(votes, key=lambda v: -v.weight):
        if all(hypot(vote.x - v.x, vote.y - v.y) > 22 for v in distinct):
            distinct.append(vote)
    return distinct


def _select(options, times):
    """Suppress short isolated excursions; replacements require real heatmap peaks."""
    best = [votes[0] if votes else None for votes in options]
    selected = best.copy()
    for length in (1, 2, 3):
        for i in range(1, len(best) - length):
            a, b = i - 1, i + length
            left, right = selected[a], selected[b]
            if left is None or right is None or any(p is None for p in selected[i:b]):
                continue
            span = times[b] - times[a]
            if span > .18:
                continue
            # A racket contact can genuinely reverse motion. Estimate the
            # maximum plausible excursion from both outside velocities and
            # the separation of the endpoints. For a longer return path
            # allow proportionally more distance.
            gate = max(75., 1.25 * hypot(right.x-left.x, right.y-left.y))
            for first, last in ((a-1, a), (b, b+1)):
                if 0 <= first and last < len(best) and selected[first] and selected[last]:
                    dt = times[last] - times[first]
                    if dt < .075:
                        p, q = selected[first], selected[last]
                        gate = max(gate, 1.25 * hypot(q.x-p.x, q.y-p.y) * span / dt)
            expected = []
            for fid in range(i, b):
                alpha = (times[fid] - times[a]) / span
                expected.append((left.x+alpha*(right.x-left.x), left.y+alpha*(right.y-left.y)))
            if any(hypot(selected[f].x-x, selected[f].y-y) <= gate
                   for f, (x, y) in enumerate(expected, i)):
                continue
            for fid, (x, y) in enumerate(expected, i):
                selected[fid] = next((v for v in options[fid][1:]
                                      if hypot(v.x-x, v.y-y) < min(gate/2, 42.)), None)
    return selected


class BallTracker:
    """Offline RGB stream. Construct one tracker per shot and finish with its PTS."""

    def __init__(self, model_path=DEFAULT_MODEL):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(str(model_path), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        self.detector = BallDetector(lambda x: session.run(None, {name: x})[0], model_path)
        self._pending = defaultdict(list)
        self._options = []
        self._size = None
        self._count = 0
        self._finished = False

    def _infer(self, tensor, last_index):
        for ch, candidates in enumerate(self.detector.infer_candidates(tensor)):
            target = last_index - 2 + ch
            if 0 <= target < self._count:
                self._pending[target].append((ch, candidates))
        complete = last_index - 2
        if 0 <= complete < self._count:
            self._options.append(_fuse(self._pending.pop(complete)))

    def add(self, frame_rgb):
        if self._finished:
            raise RuntimeError("该轨迹已经结束")
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
            raise ValueError("球检测需要 RGB uint8 图像")
        height, width = frame_rgb.shape[:2]
        if self._size is not None and self._size != (width, height):
            raise ValueError("片段中途改变了分辨率，请分段处理")
        self._size = (width, height)
        self._count += 1
        self._infer(self.detector.build_input(frame_rgb), self._count - 1)

    def finish(self, times):
        if self._finished:
            raise RuntimeError("该轨迹已经结束")
        times = np.asarray(times, dtype=float)
        if (times.shape != (self._count,) or not np.isfinite(times).all()
                or (np.diff(times) <= 0).any()):
            raise ValueError("每帧需要一个严格递增的时间戳")
        self._finished = True
        if self._size is None:
            return []
        for i in range(2):
            self._infer(self.detector.build_flush_input(), self._count + i)
        width, height = self._size
        result = []
        for v in _select(self._options, times):
            result.append(None if v is None else {
                "x": v.x * width / 1920, "y": v.y * height / 1080,
                "confidence": v.confidence, "windows": v.windows, "source": "detector",
            })
        return result

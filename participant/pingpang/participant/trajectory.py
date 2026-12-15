"""Three-window voting and isolated spike removal in the 1080p reference plane."""
from __future__ import annotations
from dataclasses import dataclass
from math import hypot
import numpy as np


@dataclass(frozen=True)
class BallPoint:
    frame_id: int
    x: float
    y: float
    confidence: float


def vote_trajectory(observations, n_frames):
    """Fuse spatial agreement of predictions for the same original frame."""
    result = []
    for fid in sorted(observations):
        if not 0 <= fid < n_frames:
            continue
        candidates = [(c, np.asarray(p)) for c, pp in sorted(observations[fid])
                      for p in pp if p[2] > .55]
        if not candidates:
            continue
        options = []
        for _, p in candidates:
            near = [(c, q) for c, q in candidates if np.linalg.norm(p[:2] - q[:2]) < 22]
            weights = np.asarray([(1.5 if c == 1 else 1) * q[2] for c, q in near])
            pos = np.average([q[:2] for _, q in near], axis=0, weights=weights)
            options.append((float(weights.sum()), pos, max(q[2] for _, q in near)))
        _, pos, confidence = max(options, key=lambda item: item[0])
        result.append(BallPoint(fid, float(pos[0]), float(pos[1]), float(confidence)))
    return result


def clean_trajectory_outliers(pts: np.ndarray, max_dev: float = 90.0,
                              ratio_th: float = 2.5) -> np.ndarray:
    """Remove isolated single-frame teleportation spikes before ballistic fitting."""
    if max_dev <= 0 or len(pts) < 3:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    for i in range(1, len(pts) - 1):
        f0, x0, y0 = pts[i - 1, :3]
        f1, x1, y1 = pts[i, :3]
        f2, x2, y2 = pts[i + 1, :3]
        dt = f2 - f0
        if dt <= 0 or dt > 4:
            continue
        alpha = (f1 - f0) / dt
        ix = x0 + alpha * (x2 - x0)
        iy = y0 + alpha * (y2 - y0)
        dev = hypot(x1 - ix, y1 - iy)
        d01 = hypot(x1 - x0, y1 - y0)
        d12 = hypot(x2 - x1, y2 - y1)
        d02 = hypot(x2 - x0, y2 - y0)
        if dev > max_dev and min(d01, d12) > max_dev and (d01 + d12) > ratio_th * max(d02, 20.0):
            keep[i] = False
    return pts[keep]

"""Contact inference from temporally voted trajectories and table geometry.

A contact is a downward discontinuity of vertical image velocity; perspective
means it need not be a y maximum. A regularized shared quadratic term models
smooth flight without inventing arbitrary curvature from five observations.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil
import cv2
import numpy as np
from core.types import Landing
from .table_detector import local_box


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


def infer_events(points, width, height, n_frames, table_observations=None,
                 polygon=None, polygon_box=None, config=None):
    """Return finite, unique events; geometry and thresholds use a 1080p plane."""
    cfg = config or {}
    window = float(cfg.get('fit_half_window', 2.5))
    ridge = float(cfg.get('gravity_regularization', 4.0))
    min_jump = float(cfg.get('min_vertical_impulse', 15.0))
    max_error = float(cfg.get('max_fit_error', 6.0))
    polygon_margin = float(cfg.get('polygon_margin', 20.0))
    pts = np.asarray([(p.frame_id, p.x * 1920 / width, p.y * 1080 / height)
                      for p in sorted(points, key=lambda p: p.frame_id)
                      if p.confidence >= .65 and np.isfinite([p.x, p.y]).all()], dtype=float)
    if len(pts) < 5:
        return []
    curvature = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if b[0] - a[0] == c[0] - b[0] == 1:
            curvature.append(c[2] - 2 * b[2] + a[2])
    gravity = max(.5, float(np.median(curvature)) / 2) if curvature else 1.5
    raw = []
    for t0 in np.arange(1, n_frames - 1, .25):
        nearby = pts[np.abs(pts[:, 0] - t0) <= window]
        t = nearby[:, 0] - t0
        if len(t) < 5 or np.count_nonzero(t < 0) < 2 or np.count_nonzero(t > 0) < 2:
            continue
        design = np.column_stack([np.ones_like(t), t, np.maximum(t, 0), t * t])
        augmented = np.vstack([design, [0, 0, 0, ridge]])
        target = np.vstack([nearby[:, 1:], [0, ridge * gravity]])
        fit = np.linalg.lstsq(augmented, target, rcond=None)[0]
        vx, vy = fit[1]
        dx, dy = fit[2]
        jump = -dy
        if jump < min_jump:
            continue
        error = float(np.sqrt(np.mean((design @ fit - nearby[:, 1:]) ** 2)))
        if error > max_error or abs(dx) > .5 * jump:
            continue
        if not -.8 <= fit[3, 1] <= 6 or vy < -8:
            continue
        if vx * (vx + dx) < 0 and min(abs(vx), abs(vx + dx)) > 8:
            continue
        x, y = fit[0]
        if not (np.isfinite([x, y]).all() and 0 <= x < 1920 and 0 <= y < 1080):
            continue
        box = local_box(table_observations, t0) if table_observations else None
        if box is not None and not (box[0] - 20 <= x <= box[2] + 20 and
                                    box[1] - 20 <= y <= box[3] + 20):
            continue
        if polygon is not None:
            # A static color outline becomes invalid if the camera moves.
            stable = box is None or polygon_box is None or np.max(np.abs(box - polygon_box)) <= 60
            if stable and cv2.pointPolygonTest(polygon, (float(x), float(y)), True) < -polygon_margin:
                continue
        raw.append((float(jump / (1 + error)), float(t0), float(x), float(y)))
    chosen = []
    for proposal in sorted(raw, key=lambda p: -p[0]):
        if any(abs(proposal[1] - old[1]) < 3 for old in chosen):
            continue
        chosen.append(proposal)
    return [Landing(int(ceil(t)), x * width / 1920, y * height / 1080)
            for _, t, x, y in sorted(chosen, key=lambda p: p[1])
            if 0 <= ceil(t) < n_frames]

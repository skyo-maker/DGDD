"""Turn a voted ball trajectory into schema-valid table contacts for one shot."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from math import floor, hypot, isfinite, nextafter
from pathlib import Path

import cv2
import numpy as np

from core.types import Landing
from .ballistics import fitted_contacts
from .table_detector import local_box
from .trajectory import BallPoint, clean_trajectory_outliers, vote_trajectory  # V2 public API


@lru_cache(maxsize=1)
def default_config():
    path = Path(__file__).with_name('configs') / 'inference.json'
    return json.loads(path.read_text(encoding='utf8'))


@dataclass(frozen=True)
class Contact:
    time: float  # 25 FPS units in the current shot
    x: float     # 1920 x 1080 reference plane
    y: float
    score: float
    half: int | None


def _table_half(x, y, box, polygon, horizontal_flight):
    if polygon is not None:
        corners = polygon.reshape(-1, 2)
        box = (*corners.min(axis=0), *corners.max(axis=0))
    if box is None:
        return None  # No geometric evidence to reject two nearby bounces.
    x1, y1, x2, y2 = box
    if horizontal_flight or max(20., x2-x1) / max(20., y2-y1) >= 1.45:
        return int(x > .5*(x1+x2))
    return int(y < .5*(y1+y2))


def _select_contacts(proposals, times, use_half_filter):
    # Suppress candidates closer than 3 equivalent frames to a stronger fit.
    suppressed = set()
    peaks = []
    for p in sorted(proposals, key=lambda p: -p.score):
        tick = round(4*p.time)
        if tick not in suppressed:
            peaks.append(p)
            suppressed.update(range(tick-11, tick+12))
    kept = []
    for p in sorted(peaks, key=lambda p: p.time):
        if use_half_filter and kept and p.half is not None and p.half == kept[-1].half:
            prev = kept[-1]
            if 2 <= p.time-prev.time <= 7.5 and hypot(p.x-prev.x, p.y-prev.y) <= 170:
                obs = times[times.searchsorted(prev.time-.5):times.searchsorted(p.time+.5, side='right')]
                gap = max(np.diff(obs)) if len(obs) >= 2 else p.time-prev.time
                if gap < 6:
                    if p.score <= 1.75*prev.score:
                        continue
                    kept.pop()
        kept.append(p)
    return kept


def sanitize_events(events, width, height, n_frames, scores=None):
    """Reject invalid frames/nonfinite coordinates; keep strongest nearby event."""
    kept = defaultdict(list)
    ranked = events if scores is None else [ev for _, ev in sorted(
        zip(scores, events), key=lambda pair: -pair[0])]
    for ev in ranked:
        if not (0 <= ev.frame_id < n_frames and isfinite(ev.x) and isfinite(ev.y)):
            continue
        x = min(max(0., ev.x), nextafter(float(width), 0.))
        y = min(max(0., ev.y), nextafter(float(height), 0.))
        if any(hypot(x-old.x, y-old.y) <= 50 for fid in range(ev.frame_id-1, ev.frame_id+2)
               for old in kept.get(fid, ())):
            continue
        kept[ev.frame_id].append(Landing(ev.frame_id, x, y))
    return [ev for fid in sorted(kept) for ev in kept[fid]]


def infer_events(points, width, height, n_frames, table_observations=None,
                 polygon=None, polygon_box=None, config=None, fps=25.):
    """Input points and returned landings use width x height; geometry uses 1080p."""
    cfg = {**default_config(), **(config or {})}
    if width <= 0 or height <= 0 or n_frames < 5:
        return []
    scale = 25. / fps if isfinite(fps) and fps > 0 else 1.
    pts = np.asarray([(p.frame_id*scale, p.x*1920/width, p.y*1080/height)
                      for p in sorted(points, key=lambda p: p.frame_id)
                      if 0 <= p.frame_id < n_frames and p.confidence >= cfg['min_point_confidence']
                      and isfinite(p.x) and isfinite(p.y) and isfinite(p.confidence)])
    pts = clean_trajectory_outliers(pts, cfg['outlier_max_deviation'])
    if len(pts) < 5:
        return []
    breaks = np.flatnonzero(np.diff(pts[:, 0]) > cfg['dead_ball_gap_frames']) + 1
    events, scores = [], []
    for chunk in np.split(pts, breaks):
        if len(chunk) < 5:
            continue
        speeds = np.median(np.abs(np.diff(chunk[:, 1:3], axis=0)), axis=0)
        horizontal = len(chunk) >= 6 and speeds[0] > 1.8 * max(1., speeds[1])
        proposals = []
        for t, (x, y), score in fitted_contacts(chunk, (n_frames-1)*scale, cfg):
            if not (0 <= x < 1920 and 0 <= y < 1080):
                continue
            box = local_box(table_observations, t/scale) if table_observations else None
            if box is not None and not (box[0]-20 <= x <= box[2]+20 and box[1]-20 <= y <= box[3]+20):
                continue
            stable = box is None or polygon_box is None or np.max(np.abs(box-polygon_box)) <= 60
            outline = polygon if stable else None
            if outline is not None and cv2.pointPolygonTest(outline, (float(x), float(y)), True) < -cfg['polygon_margin']:
                continue
            half = _table_half(x, y, box, outline, horizontal)
            proposals.append(Contact(t, x, y, score, half))
        for p in _select_contacts(proposals, chunk[:, 0], cfg['use_same_half_filter']):
            fid = floor(p.time/scale + cfg['frame_round_delta'] + .5)
            events.append(Landing(fid, p.x * width/1920, p.y * height/1080))
            scores.append(p.score)
    return sanitize_events(events, width, height, n_frames, scores)

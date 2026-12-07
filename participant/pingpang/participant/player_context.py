"""NB07/NB08/NB21/NB22/NB23: Lightweight player/racket context, closed-set tracking,
handedness estimation, interaction graph, torso occlusion, and wrist repulsion."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import exp, hypot
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class PlayerDet:
    """Single-frame player or racket detection in canonical 1080p coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    label: str = "player"


@dataclass(frozen=True)
class PlayerTrackPoint:
    """Tracked player state with anatomical wrist anchors & optional racket center."""

    frame_id: int
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    court_side: str
    left_wrist: tuple[float, float]
    right_wrist: tuple[float, float]
    racket_center: tuple[float, float] | None
    confidence: float


@dataclass(frozen=True)
class PlayerProfile:
    """Closed-set player profile including inferred dominant & toss hands."""

    track_id: int
    court_side: str
    dominant_hand: str  # "right" or "left"
    toss_hand: str      # "left" or "right"
    hand_confidence: float
    frame_count: int


def _clip_box(box: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter + 1e-6))


class PlayerDetector:
    """NB07: Lightweight player+racket detector with frame-stride & linear interpolation."""

    def __init__(self, infer_fn: Callable[[np.ndarray], list[PlayerDet]] | None = None,
                 stride: int = 3, input_size: tuple[int, int] = (384, 640)):
        self.infer_fn = infer_fn
        self.stride = max(1, int(stride))
        self.input_size = input_size

    @property
    def available(self) -> bool:
        return self.infer_fn is not None

    def should_run(self, frame_id: int) -> bool:
        return self.infer_fn is not None and (int(frame_id) % self.stride == 0)

    def detect_frame(self, frame_rgb: np.ndarray, src_wh: tuple[int, int] | None = None) -> list[PlayerDet]:
        """Run underlying detector if present; coordinates normalized into 1920x1080."""
        if self.infer_fn is None or frame_rgb is None:
            return []
        h, w = frame_rgb.shape[:2]
        dets = self.infer_fn(frame_rgb) or []
        if src_wh is not None:
            sw, sh = float(src_wh[0]), float(src_wh[1])
        else:
            sw, sh = float(w), float(h)
        sx = 1920.0 / max(1.0, sw)
        sy = 1080.0 / max(1.0, sh)
        out: list[PlayerDet] = []
        for d in dets:
            bx = _clip_box(d.bbox_xyxy)
            # Assume caller outputs source pixel coords when max > 1.5, else normalized [0, 1]
            if bx[2] <= 1.5 and bx[3] <= 1.5:
                nb = (bx[0] * 1920.0, bx[1] * 1080.0, bx[2] * 1920.0, bx[3] * 1080.0)
            else:
                nb = (bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy)
            out.append(PlayerDet(nb, float(d.confidence), int(d.class_id), str(d.label)))
        return out


def interpolate_player_observations(
    raw_tracks: dict[int, list[PlayerTrackPoint]],
    n_frames: int,
    max_gap: int = 6,
) -> dict[int, list[PlayerTrackPoint]]:
    """NB07: Linearly interpolate per-track player boxes across stride gaps (<= max_gap)."""
    if not raw_tracks:
        return {}
    by_tid: dict[int, list[PlayerTrackPoint]] = defaultdict(list)
    for fid, pts in raw_tracks.items():
        for pt in pts:
            by_tid[pt.track_id].append(pt)

    out: dict[int, list[PlayerTrackPoint]] = defaultdict(list)
    for tid, seq in by_tid.items():
        seq.sort(key=lambda p: p.frame_id)
        for i, cur in enumerate(seq):
            if 0 <= cur.frame_id < n_frames:
                out[cur.frame_id].append(cur)
            if i + 1 >= len(seq):
                continue
            nxt = seq[i + 1]
            gap = nxt.frame_id - cur.frame_id
            if gap <= 1 or gap > max_gap:
                continue
            for f in range(cur.frame_id + 1, nxt.frame_id):
                if not (0 <= f < n_frames):
                    continue
                alpha = float(f - cur.frame_id) / float(gap)
                box = tuple(cur.bbox_xyxy[k] + alpha * (nxt.bbox_xyxy[k] - cur.bbox_xyxy[k]) for k in range(4))
                lw = (
                    cur.left_wrist[0] + alpha * (nxt.left_wrist[0] - cur.left_wrist[0]),
                    cur.left_wrist[1] + alpha * (nxt.left_wrist[1] - cur.left_wrist[1]),
                )
                rw = (
                    cur.right_wrist[0] + alpha * (nxt.right_wrist[0] - cur.right_wrist[0]),
                    cur.right_wrist[1] + alpha * (nxt.right_wrist[1] - cur.right_wrist[1]),
                )
                rc = None
                if cur.racket_center is not None and nxt.racket_center is not None:
                    rc = (
                        cur.racket_center[0] + alpha * (nxt.racket_center[0] - cur.racket_center[0]),
                        cur.racket_center[1] + alpha * (nxt.racket_center[1] - cur.racket_center[1]),
                    )
                conf = min(cur.confidence, nxt.confidence) * (1.0 - 0.05 * min(gap, 5))
                out[f].append(PlayerTrackPoint(
                    frame_id=f,
                    track_id=tid,
                    bbox_xyxy=box,
                    court_side=cur.court_side,
                    left_wrist=lw,
                    right_wrist=rw,
                    racket_center=rc,
                    confidence=float(conf),
                ))
    for fid in out:
        out[fid].sort(key=lambda p: p.track_id)
    return dict(out)


def _infer_court_side(box: tuple[float, float, float, float],
                      table_box: tuple[float, float, float, float] | None) -> str:
    cx, cy = _box_center(box)
    if table_box is None:
        return "left" if cx < 960.0 else "right"
    tcx, tcy = _box_center(table_box)
    tw = max(1.0, table_box[2] - table_box[0])
    th = max(1.0, table_box[3] - table_box[1])
    # Distinguish side-view (wide horizontal table -> left/right) vs head-on/diagonal (near/far or left/right)
    nx = (cx - tcx) / (0.5 * tw)
    ny = (cy - tcy) / (0.5 * th)
    if abs(nx) >= abs(ny):
        return "left" if nx < 0 else "right"
    return "far" if ny < 0 else "near"


def _estimate_wrists(
    box: tuple[float, float, float, float],
    court_side: str,
    table_box: tuple[float, float, float, float] | None,
    racket_center: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Estimate viewer-left & viewer-right wrist anchors inside/near upper torso."""
    x1, y1, x2, y2 = box
    w = max(8.0, x2 - x1)
    h = max(12.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy_arm = y1 + 0.42 * h
    if table_box is not None:
        tcx, tcy = _box_center(table_box)
        if tcy < y1 + 0.35 * h:  # near player leaning forward toward table
            cy_arm = y1 + 0.34 * h
        elif tcy > y2 - 0.15 * h:  # far player behind table
            cy_arm = y1 + 0.50 * h
    # Left & right extended wrist points shifted slightly toward table if visible
    toward_x = 0.0
    if table_box is not None:
        tcx = 0.5 * (table_box[0] + table_box[2])
        toward_x = float(np.clip((tcx - cx) / max(100.0, w), -0.15, 0.15)) * w
    lw = (float(x1 + 0.18 * w + max(0.0, -toward_x)), float(cy_arm))
    rw = (float(x2 - 0.18 * w + max(0.0, toward_x)), float(cy_arm))
    if racket_center is not None:
        dl = hypot(racket_center[0] - lw[0], racket_center[1] - lw[1])
        dr = hypot(racket_center[0] - rw[0], racket_center[1] - rw[1])
        if dl <= dr:
            lw = (0.3 * lw[0] + 0.7 * racket_center[0], 0.3 * lw[1] + 0.7 * racket_center[1])
        else:
            rw = (0.3 * rw[0] + 0.7 * racket_center[0], 0.3 * rw[1] + 0.7 * racket_center[1])
    return lw, rw


def _median_table_box(table_observations: Sequence[tuple[int, Any]] | None) -> tuple[float, float, float, float] | None:
    if not table_observations:
        return None
    boxes = [np.asarray(b, dtype=float) for _, b in table_observations if b is not None]
    if not boxes:
        return None
    med = np.median(np.vstack(boxes), axis=0)
    return _clip_box(med)


class ClosedSetPlayerTracker:
    """NB08: Closed-set player ID lock (0..max_players-1) with occlusion continuity."""

    def __init__(self, max_players: int = 4, min_conf: float = 0.25):
        self.max_players = max(2, int(max_players))
        self.min_conf = float(min_conf)

    def track_sequence(
        self,
        player_observations: dict[int, Sequence[PlayerDet]] | Sequence[tuple[int, Sequence[PlayerDet]]],
        table_observations: Sequence[tuple[int, Any]] | None = None,
        n_frames: int | None = None,
        max_interp_gap: int = 6,
    ) -> dict[int, list[PlayerTrackPoint]]:
        if isinstance(player_observations, dict):
            frame_items = sorted(player_observations.items(), key=lambda kv: kv[0])
        else:
            frame_items = sorted(player_observations, key=lambda kv: kv[0])
        if not frame_items:
            return {}

        table_box = _median_table_box(table_observations)
        raw_tracks: dict[int, list[PlayerTrackPoint]] = {}
        active_state: dict[int, tuple[tuple[float, float, float, float], str, int]] = {}
        next_tid = 0
        observed_max_fid = max(fid for fid, _ in frame_items)
        total_frames = int(n_frames) if n_frames is not None else (observed_max_fid + 1)

        # Build canonical slot ordering from first non-empty observation
        for fid, dets in frame_items:
            players = [d for d in dets if d.label in ("player", "person", "0", "") and d.confidence >= self.min_conf]
            rackets = [d for d in dets if d.label in ("racket", "paddle", "1") and d.confidence >= self.min_conf]
            if not players:
                continue

            # Keep top K by area * confidence
            players.sort(
                key=lambda d: -(d.confidence * max(1.0, (d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1])))
            )
            players = players[:self.max_players]
            racket_centers = [_box_center(_clip_box(r.bbox_xyxy)) for r in rackets]

            assigned: list[tuple[int, PlayerDet, str]] = []
            used_tids: set[int] = set()
            used_dets: set[int] = set()

            if active_state:
                # Score every (tid, det_idx) pair by same court_side + IoU - center distance
                pairs: list[tuple[float, int, int, str]] = []
                for di, det in enumerate(players):
                    bx = _clip_box(det.bbox_xyxy)
                    cx, cy = _box_center(bx)
                    side = _infer_court_side(bx, table_box)
                    for tid, (prev_bx, prev_side, last_f) in active_state.items():
                        pcx, pcy = _box_center(prev_bx)
                        iou = _box_iou(bx, prev_bx)
                        dist = hypot(cx - pcx, cy - pcy)
                        ph = max(24.0, prev_bx[3] - prev_bx[1])
                        dt = max(1, fid - last_f)
                        # Reject impossible teleport only if no overlap and far away across 1 frame
                        max_step = max(180.0, 2.2 * ph * min(dt, 8))
                        if dist > max_step and iou < 0.05:
                            continue
                        side_bonus = 1.5 if side == prev_side else -1.5
                        score = side_bonus + 3.0 * iou - dist / max(80.0, ph)
                        pairs.append((score, tid, di, side))
                pairs.sort(key=lambda x: -x[0])
                for score, tid, di, side in pairs:
                    if tid in used_tids or di in used_dets:
                        continue
                    used_tids.add(tid)
                    used_dets.add(di)
                    # Keep stable closed-set side once initialized if close
                    prev_side = active_state[tid][1]
                    assigned.append((tid, players[di], prev_side))

            # Assign any unmatched detections into free closed-set IDs (reuse missing slots first)
            remaining = [di for di in range(len(players)) if di not in used_dets]
            # Sort deterministically by x, y so track IDs are consistent
            remaining.sort(key=lambda di: _box_center(_clip_box(players[di].bbox_xyxy)))
            for di in remaining:
                det = players[di]
                bx = _clip_box(det.bbox_xyxy)
                side = _infer_court_side(bx, table_box)
                free_side_tids = [t for t, (_, s, _) in active_state.items() if t not in used_tids and s == side]
                if free_side_tids:
                    tid = min(free_side_tids)
                elif len(active_state) < self.max_players:
                    tid = next_tid
                    next_tid += 1
                else:
                    free_any = [t for t in active_state if t not in used_tids]
                    if not free_any:
                        continue
                    cx, cy = _box_center(bx)
                    tid = min(free_any, key=lambda t: hypot(cx - _box_center(active_state[t][0])[0],
                                                            cy - _box_center(active_state[t][0])[1]))
                used_tids.add(tid)
                used_dets.add(di)
                assigned.append((tid, det, side))

            frame_pts: list[PlayerTrackPoint] = []
            for tid, det, side in assigned:
                bx = _clip_box(det.bbox_xyxy)
                rc_best = None
                if racket_centers:
                    cx, cy = _box_center(bx)
                    diag = max(30.0, hypot(bx[2] - bx[0], bx[3] - bx[1]))
                    rc_best = min(racket_centers, key=lambda c: hypot(c[0] - cx, c[1] - cy))
                    if hypot(rc_best[0] - cx, rc_best[1] - cy) > 0.9 * diag:
                        rc_best = None
                lw, rw = _estimate_wrists(bx, side, table_box, rc_best)
                active_state[tid] = (bx, side, int(fid))
                frame_pts.append(PlayerTrackPoint(
                    frame_id=int(fid),
                    track_id=int(tid),
                    bbox_xyxy=bx,
                    court_side=side,
                    left_wrist=lw,
                    right_wrist=rw,
                    racket_center=rc_best,
                    confidence=float(det.confidence),
                ))
            frame_pts.sort(key=lambda p: p.track_id)
            raw_tracks[int(fid)] = frame_pts

        if max_interp_gap > 1:
            return interpolate_player_observations(raw_tracks, total_frames, max_gap=max_interp_gap)
        return raw_tracks


def infer_dominant_hands(
    tracks: dict[int, list[PlayerTrackPoint]],
    ball_points: Sequence[Any] | None = None,
    table_box: tuple[float, float, float, float] | None = None,
    first_n_frames: int = 120,
) -> dict[int, PlayerProfile]:
    """NB08: Zero-shot estimation of dominant racket hand & opposite toss hand per player."""
    by_tid: dict[int, list[PlayerTrackPoint]] = defaultdict(list)
    for pts in tracks.values():
        for p in pts:
            by_tid[p.track_id].append(p)

    ball_map: dict[int, tuple[float, float]] = {}
    if ball_points:
        for bp in ball_points:
            fid = int(getattr(bp, "frame_id", bp[0] if isinstance(bp, (tuple, list)) else -1))
            bx = float(getattr(bp, "x", bp[1] if isinstance(bp, (tuple, list)) else 0.0))
            by = float(getattr(bp, "y", bp[2] if isinstance(bp, (tuple, list)) else 0.0))
            if fid >= 0 and np.isfinite([bx, by]).all():
                ball_map[fid] = (bx, by)

    profiles: dict[int, PlayerProfile] = {}
    for tid, seq in by_tid.items():
        seq.sort(key=lambda p: p.frame_id)
        if not seq:
            continue
        side_counts: dict[str, int] = defaultdict(int)
        for p in seq:
            side_counts[p.court_side] += 1
        court_side = max(side_counts.items(), key=lambda kv: kv[1])[0]

        early = [p for p in seq if p.frame_id <= seq[0].frame_id + first_n_frames]
        if len(early) < 3:
            early = seq

        # Signal 1: direct racket proximity
        racket_votes_l = 0.0
        racket_votes_r = 0.0
        # Signal 2: ball-to-wrist proximity in near-player interactions
        ball_votes_l = 0.0
        ball_votes_r = 0.0
        # Signal 3: wrist dynamic motion variance (left vs right side edge speed)
        l_speeds: list[float] = []
        r_speeds: list[float] = []

        for idx, p in enumerate(early):
            h = max(20.0, p.bbox_xyxy[3] - p.bbox_xyxy[1])
            if p.racket_center is not None:
                dl = hypot(p.racket_center[0] - p.left_wrist[0], p.racket_center[1] - p.left_wrist[1]) / h
                dr = hypot(p.racket_center[0] - p.right_wrist[0], p.racket_center[1] - p.right_wrist[1]) / h
                if dl + 0.03 < dr:
                    racket_votes_l += 1.0
                elif dr + 0.03 < dl:
                    racket_votes_r += 1.0

            bxy = ball_map.get(p.frame_id)
            if bxy is not None:
                dl = hypot(bxy[0] - p.left_wrist[0], bxy[1] - p.left_wrist[1]) / h
                dr = hypot(bxy[0] - p.right_wrist[0], bxy[1] - p.right_wrist[1]) / h
                # Closer than 1.2x player height indicates strike/serve proximity
                if min(dl, dr) < 1.2:
                    if dl + 0.04 < dr:
                        ball_votes_l += exp(-dl * dl / 0.25)
                    elif dr + 0.04 < dl:
                        ball_votes_r += exp(-dr * dr / 0.25)

            if idx > 0 and 1 <= p.frame_id - early[idx - 1].frame_id <= 4:
                prev = early[idx - 1]
                dt = float(p.frame_id - prev.frame_id)
                l_speeds.append(hypot(p.left_wrist[0] - prev.left_wrist[0], p.left_wrist[1] - prev.left_wrist[1]) / (dt * h))
                r_speeds.append(hypot(p.right_wrist[0] - prev.right_wrist[0], p.right_wrist[1] - prev.right_wrist[1]) / (dt * h))

        l_var = float(np.var(l_speeds)) * 50.0 if l_speeds else 0.0
        r_var = float(np.var(r_speeds)) * 50.0 if r_speeds else 0.0

        score_left = 3.0 * racket_votes_l + 1.5 * ball_votes_l + l_var
        score_right = 3.0 * racket_votes_r + 1.5 * ball_votes_r + r_var
        # Prior bias slightly toward right hand only when completely uninformative
        if abs(score_right - score_left) < 1e-4:
            dom = "right"
            conf = 0.55
        elif score_left > score_right:
            dom = "left"
            conf = float(np.clip(0.55 + 0.45 * (score_left - score_right) / (score_left + score_right + 1e-4), 0.55, 0.99))
        else:
            dom = "right"
            conf = float(np.clip(0.55 + 0.45 * (score_right - score_left) / (score_left + score_right + 1e-4), 0.55, 0.99))
        toss = "right" if dom == "left" else "left"
        profiles[tid] = PlayerProfile(
            track_id=tid,
            court_side=court_side,
            dominant_hand=dom,
            toss_hand=toss,
            hand_confidence=conf,
            frame_count=len(seq),
        )
    return profiles


def _window_tracks(tracks: dict[int, list[PlayerTrackPoint]], center_f: int, half_w: int = 2) -> list[PlayerTrackPoint]:
    pts: list[PlayerTrackPoint] = []
    for f in range(center_f - half_w, center_f + half_w + 1):
        pts.extend(tracks.get(f, ()))
    return pts


def _dominant_wrist(pt: PlayerTrackPoint, profiles: dict[int, PlayerProfile] | None) -> tuple[float, float]:
    if pt.racket_center is not None:
        return pt.racket_center
    prof = profiles.get(pt.track_id) if profiles else None
    if prof is not None and prof.dominant_hand == "left":
        return pt.left_wrist
    return pt.right_wrist


def _toss_wrist(pt: PlayerTrackPoint, profiles: dict[int, PlayerProfile] | None) -> tuple[float, float]:
    prof = profiles.get(pt.track_id) if profiles else None
    if prof is not None and prof.toss_hand == "right":
        return pt.right_wrist
    return pt.left_wrist


def compute_wrist_repulsion_score(
    tracks: dict[int, list[PlayerTrackPoint]],
    profiles: dict[int, PlayerProfile] | None,
    t0: float,
    x: float,
    y: float,
    beta: float = 1.0,
    sigma: float = 0.35,
    lam: float = 0.15,
) -> tuple[float, float, float]:
    """NB23: Compute repulsion S = beta * exp(-d^2 / (2*sigma^2)) + lam * V_wrist.

    Returns `(repulsion_score, min_norm_wrist_dist, wrist_accel_norm)`.
    """
    if not tracks:
        return 0.0, 9.9, 0.0
    fid = int(round(float(t0)))
    near_pts = _window_tracks(tracks, fid, half_w=2)
    if not near_pts:
        return 0.0, 9.9, 0.0

    # Group by track_id across [fid-2..fid+2] to measure wrist distance at fid & swing impulse
    by_tid: dict[int, list[PlayerTrackPoint]] = defaultdict(list)
    for pt in near_pts:
        by_tid[pt.track_id].append(pt)

    best_d = 9.9
    best_v_wrist = 0.0
    best_s = 0.0
    denom_sig = max(1e-4, 2.0 * sigma * sigma)

    for tid, seq in by_tid.items():
        seq.sort(key=lambda p: p.frame_id)
        center_pt = min(seq, key=lambda p: abs(p.frame_id - fid))
        h = max(24.0, center_pt.bbox_xyxy[3] - center_pt.bbox_xyxy[1])
        lw_d = hypot(x - center_pt.left_wrist[0], y - center_pt.left_wrist[1]) / h
        rw_d = hypot(x - center_pt.right_wrist[0], y - center_pt.right_wrist[1]) / h
        dom_w = _dominant_wrist(center_pt, profiles)
        dom_d = hypot(x - dom_w[0], y - dom_w[1]) / h
        d_norm = max(1e-3, min(dom_d, lw_d, rw_d))

        # Wrist acceleration peak across the local 5-frame window
        v_wrist = 0.0
        if len(seq) >= 3:
            accels = []
            for a, b, c in zip(seq, seq[1:], seq[2:]):
                dt1 = max(1.0, float(b.frame_id - a.frame_id))
                dt2 = max(1.0, float(c.frame_id - b.frame_id))
                wa = _dominant_wrist(a, profiles)
                wb = _dominant_wrist(b, profiles)
                wc = _dominant_wrist(c, profiles)
                vx1, vy1 = (wb[0] - wa[0]) / dt1, (wb[1] - wa[1]) / dt1
                vx2, vy2 = (wc[0] - wb[0]) / dt2, (wc[1] - wb[1]) / dt2
                accels.append(hypot(vx2 - vx1, vy2 - vy1) / (0.15 * h))
            if accels:
                v_wrist = float(np.clip(max(accels), 0.0, 5.0))
        elif len(seq) == 2:
            a, b = seq[0], seq[1]
            dt = max(1.0, float(b.frame_id - a.frame_id))
            wa, wb = _dominant_wrist(a, profiles), _dominant_wrist(b, profiles)
            v_wrist = float(np.clip(hypot(wb[0] - wa[0], wb[1] - wa[1]) / (dt * 0.15 * h), 0.0, 3.0))

        # Couple swing acceleration with proximity decay so remote swing never penalizes center-table bounce
        prox = exp(-(d_norm * d_norm) / denom_sig)
        s_val = float(beta * prox + lam * v_wrist * exp(-(d_norm * d_norm) / (4.0 * denom_sig)))
        if d_norm < best_d:
            best_d = float(d_norm)
            best_v_wrist = float(v_wrist)
        if s_val > best_s:
            best_s = s_val
    return float(best_s), float(best_d), float(best_v_wrist)


def extract_torso_occlusion_features(
    tracks: dict[int, list[PlayerTrackPoint]],
    ball_points: Sequence[Any] | None,
    t0: float,
    x: float,
    y: float,
) -> dict[str, float]:
    """NB22: Player torso normalized distance, bbox overlap, and occlusion-passage flag."""
    if not tracks:
        return {
            "min_torso_norm_dist": 9.9,
            "in_torso_bbox": 0.0,
            "torso_overlap_ratio": 0.0,
            "occlusion_passage_flag": 0.0,
        }
    fid = int(round(float(t0)))
    ball_by_f: dict[int, tuple[float, float]] = {}
    if ball_points:
        for bp in ball_points:
            bf = int(getattr(bp, "frame_id", bp[0] if isinstance(bp, (tuple, list)) else -1))
            if abs(bf - fid) <= 3:
                bx = float(getattr(bp, "x", bp[1] if isinstance(bp, (tuple, list)) else 0.0))
                by = float(getattr(bp, "y", bp[2] if isinstance(bp, (tuple, list)) else 0.0))
                if np.isfinite([bx, by]).all():
                    ball_by_f[bf] = (bx, by)

    near = tracks.get(fid, [])
    if not near:
        near = _window_tracks(tracks, fid, half_w=1)
    if not near:
        return {
            "min_torso_norm_dist": 9.9,
            "in_torso_bbox": 0.0,
            "torso_overlap_ratio": 0.0,
            "occlusion_passage_flag": 0.0,
        }

    min_norm = 9.9
    inside_t0 = 0.0
    for pt in near:
        x1, y1, x2, y2 = pt.bbox_xyxy
        w = max(12.0, x2 - x1)
        h = max(24.0, y2 - y1)
        # Inner torso core (exclude bottom legs, focus on upper/mid torso)
        tx1, ty1 = x1 + 0.15 * w, y1 + 0.12 * h
        tx2, ty2 = x2 - 0.15 * w, y1 + 0.72 * h
        dx = max(0.0, tx1 - x, x - tx2)
        dy = max(0.0, ty1 - y, y - ty2)
        dist = hypot(dx, dy) / h
        if dist < min_norm:
            min_norm = dist
        if tx1 <= x <= tx2 and ty1 <= y <= ty2:
            inside_t0 = 1.0

    # Check [-2..+2] window overlap and missing ball frames inside torso bbox (occlusion passage)
    in_frames = 0
    checked_frames = 0
    missing_inside_gap = 0
    for f in range(fid - 2, fid + 3):
        f_pts = tracks.get(f, [])
        if not f_pts:
            continue
        checked_frames += 1
        bx, by = ball_by_f.get(f, (x, y))
        hit_any = False
        for pt in f_pts:
            x1, y1, x2, y2 = pt.bbox_xyxy
            if x1 <= bx <= x2 and y1 <= by <= y2:
                hit_any = True
                break
        if hit_any:
            in_frames += 1
            if f not in ball_by_f:
                missing_inside_gap = 1

    overlap_ratio = float(in_frames / max(1, checked_frames))
    occlusion_flag = 1.0 if (inside_t0 > 0.5 and (overlap_ratio >= 0.4 or missing_inside_gap)) else 0.0
    return {
        "min_torso_norm_dist": float(min_norm),
        "in_torso_bbox": float(inside_t0),
        "torso_overlap_ratio": overlap_ratio,
        "occlusion_passage_flag": occlusion_flag,
    }


def build_interaction_graph(
    tracks: dict[int, list[PlayerTrackPoint]],
    profiles: dict[int, PlayerProfile] | None,
    ball_points: Sequence[Any] | None,
    candidates: Sequence[tuple[float, float, float]],
    table_box: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """NB21: Spatiotemporal Player-Racket-Ball Interaction Graph for each (t0, x, y)."""
    ball_by_f: dict[int, tuple[float, float]] = {}
    if ball_points:
        for bp in ball_points:
            bf = int(getattr(bp, "frame_id", bp[0] if isinstance(bp, (tuple, list)) else -1))
            bx = float(getattr(bp, "x", bp[1] if isinstance(bp, (tuple, list)) else 0.0))
            by = float(getattr(bp, "y", bp[2] if isinstance(bp, (tuple, list)) else 0.0))
            if bf >= 0 and np.isfinite([bx, by]).all():
                ball_by_f[bf] = (bx, by)

    results: list[dict[str, Any]] = []
    for cand in candidates:
        t0, x, y = float(cand[0]), float(cand[1]), float(cand[2])
        fid = int(round(t0))
        pts_here = tracks.get(fid, []) or _window_tracks(tracks, fid, half_w=1)
        if not pts_here:
            results.append({
                "t0": t0,
                "nearest_player_id": -1,
                "hitting_player_id": -1,
                "ball_to_racket_dist_norm": 9.9,
                "approach_dot": 0.0,
                "is_racket_hit_prob": 0.0,
                "interaction_type": "bounce",
            })
            continue

        # Estimate ball incoming velocity vector from ball_by_f around fid
        vx_in, vy_in = 0.0, 0.0
        if (fid - 1) in ball_by_f and (fid - 2) in ball_by_f:
            vx_in = ball_by_f[fid - 1][0] - ball_by_f[fid - 2][0]
            vy_in = ball_by_f[fid - 1][1] - ball_by_f[fid - 2][1]
        elif (fid + 1) in ball_by_f:
            vx_in = ball_by_f[fid + 1][0] - x
            vy_in = ball_by_f[fid + 1][1] - y
        vnorm = hypot(vx_in, vy_in) + 1e-6

        best_tid = -1
        best_racket_d = 9.9
        best_dot = 0.0
        for pt in pts_here:
            h = max(24.0, pt.bbox_xyxy[3] - pt.bbox_xyxy[1])
            rw = _dominant_wrist(pt, profiles)
            d_r = hypot(x - rw[0], y - rw[1]) / h
            # Approach cosine toward wrist
            wx, wy = rw[0] - x, rw[1] - y
            wnorm = hypot(wx, wy) + 1e-6
            app_dot = float((vx_in * wx + vy_in * wy) / (vnorm * wnorm)) if vnorm > 0.5 else 0.0
            if d_r < best_racket_d:
                best_racket_d = d_r
                best_tid = pt.track_id
                best_dot = app_dot

        rep_s, min_wd, _ = compute_wrist_repulsion_score(tracks, profiles, t0, x, y)
        torso_f = extract_torso_occlusion_features(tracks, ball_points, t0, x, y)

        inside_table = True
        if table_box is not None:
            inside_table = (table_box[0] <= x <= table_box[2] and table_box[1] <= y <= table_box[3])

        # Calibrated probability heuristic for racket strike vs table contact
        hit_logit = (
            -1.4
            + 2.4 * exp(-(best_racket_d * best_racket_d) / 0.16)
            + 0.7 * max(0.0, rep_s - 0.5)
            + (0.9 if not inside_table else 0.0)
            + 0.5 * max(0.0, best_dot)
        )
        hit_prob = float(1.0 / (1.0 + exp(-np.clip(hit_logit, -15.0, 15.0))))
        if torso_f["occlusion_passage_flag"] > 0.5 and best_racket_d > 0.35:
            itype = "torso_occluded"
        elif hit_prob >= 0.55:
            itype = "racket_hit"
        else:
            itype = "bounce"

        results.append({
            "t0": t0,
            "nearest_player_id": int(best_tid),
            "hitting_player_id": int(best_tid) if hit_prob >= 0.55 else -1,
            "ball_to_racket_dist_norm": float(best_racket_d),
            "approach_dot": float(best_dot),
            "is_racket_hit_prob": hit_prob,
            "interaction_type": itype,
        })
    return results


def is_context_serve_toss(
    pts: np.ndarray,
    tracks: dict[int, list[PlayerTrackPoint]] | None,
    profiles: dict[int, PlayerProfile] | None,
    t0: float,
    x: float,
    y: float,
    vx: float,
    vy: float,
    dx: float,
    dy: float,
    table_box: tuple[float, float, float, float] | None = None,
) -> bool:
    """Context-aware NB20: Suppress vertical hand tosses near toss-wrist without clipping 0-deg rallies."""
    sub = pts[np.abs(pts[:, 0] - t0) <= 4.0]
    if len(sub) < 4:
        return False
    x_span = float(np.ptp(sub[:, 1]))
    vx_out = vx + dx
    vy_out = vy + dy
    vertical_toss_motion = abs(vx) < 5.0 and abs(vx_out) < 7.0 and vy_out < -20.0 and x_span < 55.0
    if not vertical_toss_motion:
        return False

    if not tracks:
        # Without player context, require ball to stay outside deep table interior to protect 0-deg head-on
        if table_box is not None:
            tw = max(1.0, table_box[2] - table_box[0])
            th = max(1.0, table_box[3] - table_box[1])
            in_deep_interior = (
                table_box[0] + 0.12 * tw <= x <= table_box[2] - 0.12 * tw
                and table_box[1] + 0.15 * th <= y <= table_box[3] - 0.15 * th
            )
            if in_deep_interior:
                return False
        return True

    fid = int(round(float(t0)))
    pts_here = _window_tracks(tracks, fid, half_w=2)
    if not pts_here:
        return False
    min_toss_d = 9.9
    for pt in pts_here:
        h = max(24.0, pt.bbox_xyxy[3] - pt.bbox_xyxy[1])
        tw = _toss_wrist(pt, profiles)
        d = hypot(x - tw[0], y - tw[1]) / h
        if d < min_toss_d:
            min_toss_d = d
    # Serve toss occurs close to non-dominant toss hand (<= 0.55 * player_height)
    return min_toss_d <= 0.55


def extract_player_context_features(
    tracks: dict[int, list[PlayerTrackPoint]],
    profiles: dict[int, PlayerProfile] | None,
    ball_points: Sequence[Any] | None,
    t0: float,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    dx: float = 0.0,
    dy: float = 0.0,
    table_box: tuple[float, float, float, float] | None = None,
) -> dict[str, float]:
    """Unified numeric feature dictionary combining NB08/NB21/NB22/NB23 for event gating & Stacking."""
    rep_s, min_wrist_d, v_wrist = compute_wrist_repulsion_score(tracks, profiles, t0, x, y)
    torso = extract_torso_occlusion_features(tracks, ball_points, t0, x, y)
    graph = build_interaction_graph(tracks, profiles, ball_points, [(t0, x, y)], table_box=table_box)[0]

    fid = int(round(float(t0)))
    pts_here = _window_tracks(tracks, fid, half_w=2)
    min_toss_d = 9.9
    for pt in pts_here:
        h = max(24.0, pt.bbox_xyxy[3] - pt.bbox_xyxy[1])
        tw = _toss_wrist(pt, profiles)
        min_toss_d = min(min_toss_d, hypot(x - tw[0], y - tw[1]) / h)

    return {
        "wrist_repulsion_score": float(rep_s),
        "min_wrist_norm_dist": float(min_wrist_d),
        "wrist_swing_accel_norm": float(v_wrist),
        "min_toss_wrist_norm_dist": float(min_toss_d),
        "ball_to_racket_dist_norm": float(graph["ball_to_racket_dist_norm"]),
        "approach_dot": float(graph["approach_dot"]),
        "is_racket_hit_prob": float(graph["is_racket_hit_prob"]),
        "min_torso_norm_dist": float(torso["min_torso_norm_dist"]),
        "in_torso_bbox": float(torso["in_torso_bbox"]),
        "torso_overlap_ratio": float(torso["torso_overlap_ratio"]),
        "occlusion_passage_flag": float(torso["occlusion_passage_flag"]),
    }

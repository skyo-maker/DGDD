"""Infer contact time and pixel position from a change in the image trajectory."""

import cv2
import numpy as np


def detect_bounces(points, times, width, height, corners=None):
    """Return candidate bounces with fractional PTS and fitted ball-center pixels.

    The piecewise-quadratic impulse model and rejection thresholds follow the
    repository's V2 detector. Fit in time units of 40 ms and a 1080p reference
    plane so identical motion has the same velocity/curvature at other rates.
    The frame ID is the first frame at or after the estimated contact.
    """
    times = np.asarray(times, dtype=float)
    if (times.shape != (len(points),) or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any()):
        raise ValueError("触台检测需要逐帧且严格递增的时间戳")
    if min(width, height) <= 0:
        raise ValueError("无效的视频尺寸")
    indices = [i for i, p in enumerate(points) if p and p["confidence"] >= .65
               and np.isfinite([p["x"], p["y"]]).all()]
    if len(indices) < 5:
        return []
    scale = np.array([1920 / width, 1080 / height])
    polygon = None if corners is None else (np.asarray(corners) * scale).astype(np.float32)
    xy = np.array([[points[i]["x"], points[i]["y"]] for i in indices]) * scale
    stamps = (times - times[0]) / .04
    observed = stamps[indices]
    typical_dt = float(np.median(np.diff(stamps)))
    # Estimate smooth curvature on consecutive triples of real observations.
    intervals = np.diff(observed)
    adjacent = np.diff(indices) == 1
    velocity_y = np.diff(xy[:, 1]) / intervals
    curvature = np.diff(velocity_y) / (intervals[1:] + intervals[:-1])
    good = adjacent[1:] & adjacent[:-1] & (intervals[1:] < 2) & (intervals[:-1] < 2)
    gravity = float(np.clip(np.median(curvature[good]), .5, 4)) if good.any() else 1.5

    window = max(2.5, 2.51 * min(1.5, typical_dt))
    proposals = []
    for subframe in np.arange(1., len(times) - 1, .25):
        fid = int(subframe)
        t0 = stamps[fid] + (subframe - fid) * (stamps[fid+1] - stamps[fid])
        left, right = np.searchsorted(observed, [t0-window-1e-7, t0+window+1e-7])
        t = observed[left:right] - t0
        if len(t) < 5 or np.count_nonzero(t < -1e-7) < 2 or np.count_nonzero(t > 1e-7) < 2:
            continue
        if np.max(np.diff(t)) > max(1.85, 1.55 * typical_dt):
            continue
        design = np.column_stack([np.ones_like(t), t, np.maximum(t, 0), t*t])
        target = xy[left:right]
        fit = np.linalg.lstsq(np.vstack([design, [0, 0, 0, 4]]),
                              np.vstack([target, [0, 4 * gravity]]), rcond=None)[0]
        impulse = -fit[2, 1]
        if impulse < 15 or abs(fit[2, 0]) > .5 * impulse:
            continue
        rms = float(np.sqrt(np.mean((design @ fit - target)**2)))
        vx, vy = fit[1]
        out_vx = vx + fit[2, 0]
        if (rms > 6 or not -.8 <= fit[3, 1] <= 6 or vy < -8
                or (vx*out_vx < 0 and min(abs(vx), abs(out_vx)) > 8)):
            continue
        px, py = fit[0]
        if not (0 <= px < 1920 and 0 <= py < 1080):
            continue
        if polygon is not None and cv2.pointPolygonTest(polygon, (px, py), True) < -20:
            continue
        proposals.append((float(impulse / (1 + rms)), {
            "frame": int(np.ceil(subframe)), "time": float(times[0] + t0 * .04),
            "x": float(px / scale[0]), "y": float(py / scale[1]),
            "source": "trajectory", "support": len(t),
            "rms_px_1080": rms, "table_checked": polygon is not None,
        }))
    selected = []
    for _, event in sorted(proposals, key=lambda pair: -pair[0]):
        if all(abs(event["time"] - previous["time"]) >= .115 for previous in selected):
            selected.append(event)
    return sorted(selected, key=lambda event: event["time"])

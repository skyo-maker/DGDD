"""Contact-anchored monocular flight estimation on a fixed-camera interval."""

import numpy as np
from scipy.optimize import least_squares

from .camera import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH


def _xyz(contact, times, anchor_t, params, damping, restitution):
    # Linear drag approximates quadratic drag over one short stroke. Integrate
    # both sides from the same ball centre to preserve positional continuity.
    dt = times - anchor_t - params[5]
    distance = -np.expm1(-damping * dt) / damping
    before = dt < 0
    velocity = np.empty((len(dt), 3))
    velocity[:, :2] = np.where(before[:, None], params[:2], params[2:4])
    velocity[:, 2] = np.where(before, params[4], -restitution * params[4])
    world = contact + distance[:, None] * velocity
    world[:, 2] -= 9.81 * (dt - distance) / damping
    return world


def _fit(
    camera,
    t,
    uv,
    confidence,
    contact,
    anchor_t,
    period,
    *,
    damping=1.05,
    restitution=0.85,
    initial=None,
):
    px_scale = max(0.45, camera.width / 1920)
    sqrt_weights = np.sqrt(np.clip(confidence, 0.12, 1.0))

    # Relative tangential change is small over many bounces, though friction
    # and spin can change it. Permit a 2 m/s change at a few pixels' cost.
    def residual(p):
        world = _xyz(contact, t, anchor_t, p, damping, restitution)
        err = (camera.project(world) - uv) * sqrt_weights[:, None] / px_scale
        friction = 1.8 * (p[2:4] - 0.94 * p[:2])
        timing = 1.6 * p[5] / period
        return np.r_[err.ravel(), friction, timing]

    shift = min(0.055, period * 1.05)
    lower = [-32.0, -32.0, -32.0, -32.0, -14.0, -shift]
    upper = [32.0, 32.0, 32.0, 32.0, -0.08, shift]
    if initial is None:
        initial = [0, 0, 0, 0, -2.0, 0]
    fit = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=3.0,
        x_scale=[5, 5, 5, 5, 2, period],
        max_nfev=90,
    )
    world = _xyz(contact, t, anchor_t, fit.x, damping, restitution)
    errors = np.linalg.norm(camera.project(world) - uv, axis=1)
    return fit.x, world, errors


def _velocity_breaks(t, uv, period, width):
    """Return times of conspicuous image turns which may mark a racket hit."""
    if len(t) < 5:
        return []
    before = (uv[2:-2] - uv[:-4]) / (t[2:-2] - t[:-4])[:, None]
    after = (uv[4:] - uv[2:-2]) / (t[4:] - t[2:-2])[:, None]
    jump = np.linalg.norm(after - before, axis=1)
    speed = np.maximum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
    strong = (jump > 0.70 * speed) & (jump * period > 0.007 * width)
    candidates = np.flatnonzero(strong)
    selected = []
    for j in candidates[np.argsort(-jump[candidates])]:
        if all(abs(t[j + 2] - prev) > 2.5 * period for prev in selected):
            selected.append(t[j + 2])
    return sorted(selected)


def _time_window(t, frame, uv, center, previous, following, period, width):
    lo, hi = max(center - 0.60, previous), min(center + 0.60, following)
    subset = np.flatnonzero((t >= lo) & (t <= hi))
    if len(subset) < 5:
        return subset
    # Restrict to the contiguous run containing the observation nearest contact.
    gaps = (np.diff(t[subset]) > max(0.080, 2.55 * period)) | (np.diff(frame[subset]) > 3)
    runs = np.split(subset, np.flatnonzero(gaps) + 1)
    run = min(runs, key=lambda idx: np.min(abs(t[idx] - center)))
    for turn in _velocity_breaks(t[run], uv[run], period, width):
        if turn < center - 1.65 * period:
            lo = max(lo, turn)
        if turn > center + 1.65 * period:
            hi = min(hi, turn)
    return run[(t[run] >= lo) & (t[run] <= hi)]


def _valid_contact(camera, event):
    if event.get("u") is None or event.get("v") is None:
        return None
    point = camera.intersect([event["u"], event["v"]], z=BALL_RADIUS)
    if (
        not np.isfinite(point).all()
        or abs(point[0]) > HALF_WIDTH + 0.035
        or abs(point[1]) > HALF_LENGTH + 0.035
    ):
        return None
    return point


def reconstruct(camera, observations, events=()):
    """Fit each supported bounce separately; return source-frame keyed records.

    Observations use frame,t,u,v,confidence; t is in seconds and u,v are source
    pixels. Contact inputs use frame,u,v and an optional (sub-frame) t. Contact
    pixels denote the projected centre at the instant of bounce. No contact
    anchor means there is no flight estimate.
    """
    result = dict(samples=[], segments=[], contacts=[])
    rows = sorted(observations, key=lambda row: row["frame"])
    if not rows:
        return result
    all_frames = np.array([r["frame"] for r in rows], dtype=int)
    all_t = np.array([r["t"] for r in rows], dtype=float)
    if (
        not np.isfinite(all_t).all()
        or (np.diff(all_t) <= 0).any()
        or (np.diff(all_frames) <= 0).any()
    ):
        raise ValueError("重建需要唯一顺序帧号和严格递增的时间戳。")
    period = float(np.median(np.diff(all_t) / np.diff(all_frames))) if len(rows) > 1 else 0.04
    valid = np.array(
        [
            r.get("u") is not None
            and r.get("v") is not None
            and np.isfinite([r["u"], r["v"]]).all()
            for r in rows
        ]
    )
    indices = np.flatnonzero(valid)
    frames, t = all_frames[valid], all_t[valid]
    uv = np.array([[rows[i]["u"], rows[i]["v"]] for i in indices], dtype=float)
    conf = np.array([rows[i].get("confidence", 1) or 0.0 for i in indices])
    contacts = []
    for event in sorted(events, key=lambda e: e["frame"]):
        f = int(event["frame"])
        if not all_frames[0] <= f <= all_frames[-1]:
            continue
        point = _valid_contact(camera, event)
        if point is None:
            continue
        anchor_t = event.get("t")
        if anchor_t is None:
            anchor_t = np.interp(f, all_frames, all_t)
        if not np.isfinite(anchor_t):
            continue
        if contacts and anchor_t - contacts[-1][0] <= period:
            continue
        rec = dict(
            frame=f,
            t=float(anchor_t),
            u=float(event["u"]),
            v=float(event["v"]),
            x=float(point[0]),
            y=float(point[1]),
            z=BALL_RADIUS,
        )
        result["contacts"].append(rec)
        contacts.append((anchor_t, point, rec))
    if len(t) < 5:
        return result
    # Divide adjacent bounce windows at the strongest intervening turn, which
    # is often the opponent's return. Otherwise keep the time intervals disjoint.
    dividers = [-np.inf]
    for (a, _, _), (b, _, _) in zip(contacts, contacts[1:]):
        mask = (t > a + period) & (t < b - period)
        turns = _velocity_breaks(t[mask], uv[mask], period, camera.width)
        mid = (a + b) / 2
        dividers.append(min(turns, key=lambda x: abs(x - mid)) if turns else mid)
    dividers.append(np.inf)
    px_scale = max(0.45, camera.width / 1920)
    for i, (anchor_t, contact, rec) in enumerate(contacts):
        selected = _time_window(
            t, frames, uv, anchor_t, dividers[i], dividers[i + 1] - 1e-8, period, camera.width
        )
        if (
            len(selected) < 5
            or np.sum(t[selected] < anchor_t) < 2
            or np.sum(t[selected] > anchor_t) < 2
        ):
            continue
        ts, pixels, weights = t[selected], uv[selected], conf[selected]
        params, xyz, err = _fit(camera, ts, pixels, weights, contact, anchor_t, period)
        # A racket change near an endpoint can be shorter than the turn window.
        # Trim its inconsistent tail; do not discard isolated middle observations.
        good = err < 12 * px_scale
        while good.size > 0 and not good[0]:
            selected, good = selected[1:], good[1:]
        while good.size > 0 and not good[-1]:
            selected, good = selected[:-1], good[:-1]
        if (
            len(selected) < 5
            or np.sum(t[selected] < anchor_t) < 2
            or np.sum(t[selected] > anchor_t) < 2
        ):
            continue
        if len(selected) != len(ts):
            ts, pixels, weights = t[selected], uv[selected], conf[selected]
            params, xyz, err = _fit(camera, ts, pixels, weights, contact, anchor_t, period)
        if (
            np.sqrt(np.mean(err**2)) > 10 * px_scale
            or np.max(err) > 25 * px_scale
            or np.max(abs(xyz[:, 0])) > 2.6
            or np.max(abs(xyz[:, 1])) > 4.8
            or xyz[:, 2].max() > 2.8
            or xyz[:, 2].min() < -0.45
            or np.max(np.linalg.norm(params[:4].reshape(2, 2), axis=1)) > 29
        ):
            continue
        on_table = (abs(xyz[:, 0]) < HALF_WIDTH) & (abs(xyz[:, 1]) < HALF_LENGTH)
        if np.any(xyz[on_table, 2] < -0.025):
            continue
        # Model sensitivity is diagnostic, not a calibrated confidence interval.
        _, alt, _ = _fit(
            camera,
            ts,
            pixels,
            weights,
            contact,
            anchor_t,
            period,
            damping=0.70,
            restitution=0.70,
            initial=params,
        )
        sensitivity = float(np.max(np.linalg.norm(alt - xyz, axis=1)))
        if sensitivity > 0.75:
            continue
        az = camera.centre[:2]
        end_on = abs(az[1]) > 2.75 * abs(az[0])
        rms = float(np.sqrt(np.mean(err**2)))
        quality = "sensitive" if end_on or sensitivity > 0.22 or rms > 6 * px_scale else "anchored"
        seg = len(result["segments"])
        rec["fitted_t"] = float(anchor_t + params[5])
        result["segments"].append(
            dict(
                id=seg,
                start_frame=int(frames[selected[0]]),
                end_frame=int(frames[selected[-1]]),
                contact_frame=rec["frame"],
                quality=quality,
                reprojection_rms_px=rms,
                model_sensitivity_m=sensitivity,
                observations=len(ts),
            )
        )
        mask = (all_frames >= frames[selected[0]]) & (all_frames <= frames[selected[-1]])
        pred = _xyz(contact, all_t[mask], anchor_t, params, 1.05, 0.85)
        for idx, point in zip(np.flatnonzero(mask), pred):
            row = rows[idx]
            error = (
                float(np.linalg.norm(camera.project(point) - [row["u"], row["v"]]))
                if valid[idx]
                else None
            )
            result["samples"].append(
                dict(
                    frame=int(all_frames[idx]),
                    t=float(all_t[idx]),
                    x=float(point[0]),
                    y=float(point[1]),
                    z=float(point[2]),
                    segment=seg,
                    quality=quality,
                    reprojection_px=error,
                )
            )
    return result

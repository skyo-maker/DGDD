"""A continuous, explicitly approximate ball track for viewing a single camera shot.

The measurement fit stays intact. A second pass ties its independent strokes to
one trajectory, also using pixels that lack a well-constrained depth.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .camera import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH


def _evidence(samples, camera):
    """Undo camera motion and discard isolated detector excursions for display only."""
    uv = np.asarray([[s["u"], s["v"]] for s in samples], dtype=float)
    warp = np.asarray([s["reference_to_image"] for s in samples])
    uv = np.linalg.solve(warp[:, :, :2], (uv - warp[:, :, 2])[:, :, None])[:, :, 0]
    xyz = np.asarray([[s["x"], s["y"], s["z"]] for s in samples], dtype=float)
    t = np.array([s["t"] for s in samples])
    scale = np.ptp(camera.corners[:, 0])
    valid = np.isfinite(uv).all(axis=1)
    protected = np.array([s["source"] in ("manual", "annotation") for s in samples])
    indices = np.flatnonzero(valid)
    for i, j, k in zip(indices, indices[1:], indices[2:]):
        if protected[j] or t[k] - t[i] > .25:
            continue
        # A genuine reversal has two plausible legs. A remote single-frame
        # peak between close neighbours must not become a racket contact.
        legs = np.linalg.norm(uv[[i, k]] - uv[j], axis=1)
        speed = legs / np.abs(t[[i, k]] - t[j])
        if min(speed) > 4.5 * scale and min(legs) > max(.10 * scale, 1.4 * np.linalg.norm(uv[k]-uv[i])):
            valid[j] = False
    # Opening/closing detector windows can contain the same spurious peak
    # twice. Trim a very short prefix/suffix separated by an implausible step.
    indices = np.flatnonzero(valid)
    for seq in (indices, indices[::-1]):
        for j in range(1, min(4, len(seq))):
            a, b = seq[j-1:j+1]
            if np.linalg.norm(uv[a]-uv[b]) > max(.24, 6*abs(t[b]-t[a]))*scale:
                drop = seq[:j]
                valid[drop[~protected[drop] & ~np.isfinite(xyz[drop, 0])]] = False
    uv[~valid] = np.nan
    return t, uv, xyz


def _turns(t, uv, span):
    """Locate potential strikes in image space, including a short occluded turn."""
    seen = np.flatnonzero(np.isfinite(uv[:, 0]))
    turns = np.zeros(len(t), dtype=bool)
    if len(seen) < 3:
        return turns
    vel = np.diff(uv[seen], axis=0) / np.diff(t[seen])[:, None]
    impulse = np.linalg.norm(np.diff(vel, axis=0), axis=1)
    speed = np.linalg.norm(vel, axis=1)
    strong = (impulse > .55 * span) & (impulse > .75*np.maximum(speed[1:], speed[:-1]))
    for j in sorted(np.flatnonzero(strong), key=lambda j: -impulse[j]):
        i = seen[j+1]
        if not turns[max(0, i-2):i+3].any():
            turns[i] = True
    return turns


def _edge_returns(t, uv, seen, samples, camera):
    """Recognise a wide return just outside the same edge of the broadcast."""
    returns = {}
    span = np.ptp(camera.corners[:, 0])
    gaps = np.diff(t[seen])
    for i in np.flatnonzero((gaps >= .10) & (gaps <= .40)):
        a, b = seen[i:i+2]
        if a < 2 or b+2 >= len(t) or b-a < 3 or np.isfinite(uv[a+1:b, 0]).any():
            continue
        # Require two steps on each side, both going towards the same
        # image edge when followed from the visible court into the gap.
        ids = np.array([a-2, a-1, a, b, b+1, b+2])
        if not np.isfinite(uv[ids]).all() or min(samples[j]["confidence"] for j in ids) < .55:
            continue
        side = -1 if samples[a]["u"] < camera.width / 2 else 1
        edge = 0 if side < 0 else camera.width
        distance = np.array([side*(edge-samples[j]["u"]) for j in (a, b)])
        if distance.max() > .105*camera.width:
            continue
        steps = np.diff(uv[ids, 0].reshape(2, 3), axis=1)*np.array([[side], [-side]])
        if steps.min() < .012*span:
            continue
        out = (uv[a]-uv[a-2])/(t[a]-t[a-2])
        back = (uv[b+2]-uv[b])/(t[b+2]-t[b])
        # Intersect outgoing and returning tangents in time. Both should
        # actually reach the image edge and agree roughly on the height.
        dt = (distance[0]-distance[1]-side*back[0]*gaps[i]) / (side*(out[0]-back[0]))
        if not .15*gaps[i] <= dt <= .85*gaps[i] or side*out[0]*dt < distance[0]:
            continue
        if abs(uv[a, 1]+out[1]*dt - (uv[b, 1]+back[1]*(dt-gaps[i]))) > .25*span:
            continue
        turn = a+1+np.argmin(abs(t[a+1:b] - t[a] - dt))
        returns[a, b] = turn
    return returns


def _clear_net(points, prior, precision):
    # A through-going stroke must clear the tape. Don't lift a ball which
    # stops at the net, or goes around the posts.
    for i in np.flatnonzero(points[1:, 1] * points[:-1, 1] <= 0):
        a, b = points[i:i+2]
        if abs(a[1]-b[1]) < .001 or min(abs(a[0]), abs(b[0])) > HALF_WIDTH+.13:
            continue
        if not (np.any(abs(points[max(0, i-5):i+1, 1]) > .28)
                and np.any(abs(points[i+1:i+7, 1]) > .28)):
            continue
        f = a[1]/(a[1]-b[1])
        deficit = .178 - ((1-f)*a[2] + f*b[2])
        if deficit > 0:
            prior[i:i+2, 2] = points[i:i+2, 2] + deficit
            precision[i:i+2, 2] = 64**2


def _toss(t, uv, span, contacts):
    """A sustained rise and fall on one end before the first bounce."""
    if not contacts:
        return 0
    before = (t < contacts[0]["t"]) & (t < t[0]+1.65)
    seen = np.flatnonzero(before & np.isfinite(uv[:, 0]))
    if len(seen) < 7:
        return 0
    peak = seen[np.argmin(uv[seen, 1])]
    if (t[peak] - t[0] < .15 or t[seen[-1]] - t[peak] < .15
            or min(uv[seen[0], 1], uv[seen[-1], 1]) - uv[peak, 1] < .18*span
            or np.ptp(uv[seen, 0]) > .48*span):
        return 0
    return int(seen[-1])+1


def _opening_hand(camera, samples, uv, contacts):
    """The clip may start halfway down a toss, just before ball occlusion."""
    if not samples[-1].get("display_players") or any(e["source"] == "manual" for e in contacts):
        return None
    span = np.ptp(camera.corners[:, 0])
    if (len(uv) < 4 or not np.isfinite(uv).all() or np.any(np.diff(uv[:, 1]) < 0)
            or uv[-1, 1]-uv[0, 1] < .20*span or np.ptp(uv[:, 0]) > .06*span):
        return None
    # Only trust a visible wrist behind an end line and close to the
    # descending ball. A guessed table contact can flip depth end to end.
    wrists = [w for p in samples[-1]["display_players"] for w in p["joints3d"][15:17]
              if w and abs(w[1]) > HALF_LENGTH and .06 < w[2] < .65]
    if wrists:
        distances = np.linalg.norm(camera.project(wrists) - uv[-1], axis=1)
        if distances.min() < .065*span:
            return wrists[np.argmin(distances)]
    return None


def _solve_run(camera, samples, t, uv, xyz, contacts, toss, edge_returns, hand):
    """Sparse least squares in metres. All penalties use the actual frame times."""
    n = len(t)
    dt = np.maximum(np.diff(t), .001)
    observed = np.isfinite(uv[:, 0])
    fits = np.isfinite(xyz[:, 0])
    ids = np.flatnonzero(observed)
    rays = np.column_stack((uv[ids], np.ones(len(ids)))) @ np.linalg.inv(camera.K).T @ camera.R
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # Perpendicular distance to the image ray. Unlike intersecting a fixed
    # height plane this is well-conditioned even for a toss above the horizon.
    proj = np.eye(3) - rays[:, :, None]*rays[:, None, :]
    ray_matrix = sparse.bsr_matrix((proj, ids, np.arange(len(ids)+1)), shape=(3*len(ids), 3*n))
    ray_target = (proj @ camera.centre).ravel()
    ray_weight = np.array([100 if samples[i]["source"] == "manual" else
                           48 * samples[i]["confidence"] for i in ids])
    fit_weight = np.array([12. if s["quality"] == "anchored" else 6. for s in samples]) * fits
    fit_weight[xyz[:, 2] < 0] *= .1
    if hand is not None:
        fit_weight.fill(0)
        contacts = []
    turn = _turns(t, uv, np.ptp(camera.corners[:, 0]))
    for (a, b), apex in edge_returns.items():
        turn[a:b+1] = False
        turn[apex] = True
    # Velocity may change abruptly at a strike. A bounce releases only the
    # vertical velocity constraint. It need not land on a video frame.
    bounce = np.zeros(n, bool)
    anchors, targets, strengths = [], [], []
    for event in contacts:
        stamp = event.get("fitted_t", event["t"])
        j = np.clip(np.searchsorted(t, stamp), 1, n-1)
        f = np.clip((stamp-t[j-1])/dt[j-1], 0, 1)
        bounce[j-1:j+1] = True
        a = sparse.csr_matrix(([1-f, f], ([0, 0], [j-1, j])), shape=(1, n))
        anchors.append(sparse.kron(a, sparse.eye(3)))
        targets.extend([event["x"], event["y"], BALL_RADIUS])
        strengths.extend([90 if event["source"] == "manual" else 22] * 3)

    # Velocity changes are in m/s. Use a weak speed prior in the poorly
    # observed direction and a stronger continuity prior between strikes.
    speed = sparse.diags([-1/dt, 1/dt], [0, 1], shape=(n-1, n), format="csr")
    changes = (speed[1:] - speed[:-1]).tocsr()
    weight = np.full((n, 3), 1.65)
    weight[turn] = .12
    weight[bounce, 2] = .12
    gravity = np.zeros((n-2, 3))
    gravity[:, 2] = -9.81 * (dt[:-1]+dt[1:])*.5
    gravity[bounce[1:-1] | turn[1:-1]] = 0
    blocks = [ray_matrix, sparse.eye(3*n), sparse.kron(speed, sparse.eye(3)),
              sparse.kron(changes, sparse.eye(3)), *anchors]
    matrix = sparse.vstack(blocks, format="csr")
    target = np.concatenate((ray_target, np.nan_to_num(xyz).ravel(), np.zeros(3*(n-1)),
                             gravity.ravel(), targets))
    speed_weight = np.full((n-1, 3), .085)
    # The height of a service toss may exceed camera height. Prefer a
    # vertical arc over following the apparent motion along the table.
    speed_weight[:max(0, toss-4), :2] = .50
    base = np.concatenate((np.repeat(ray_weight, 3), np.repeat(fit_weight, 3),
                           speed_weight.ravel(), weight[1:-1].ravel(), strengths))
    # Mild court/height priors resolve unanchored depth. Reweight large image
    # residuals to keep a stray detection from creating a one-frame detour.
    prior = np.tile([0., 0., .23], (n, 1))
    precision = np.tile([.9, .30, 3.1], (n, 1)) ** 2
    precision[:toss, 2] = .7**2
    if hand is not None:
        prior[:, :2] = hand[:2]
        precision[:, :2] = 6**2
    w = base.copy()
    for iteration in range(4):
        weighted = matrix.multiply(w[:, None]).tocsr()
        lhs = weighted.T @ weighted + sparse.diags(precision.ravel())
        rhs = weighted.T @ (target*w) + (precision * prior).ravel()
        points = spsolve(lhs, rhs).reshape(-1, 3)
        if iteration == 3:
            break
        err = np.linalg.norm((ray_matrix @ points.ravel() - ray_target).reshape(-1, 3), axis=1)
        w[:3*len(ids)] = np.repeat(ray_weight / np.sqrt(np.maximum(1., err/.045)), 3)
        inside = (abs(points[:, 0]) < HALF_WIDTH) & (abs(points[:, 1]) < HALF_LENGTH)
        inside[:toss] = True
        low = inside & (points[:, 2] < BALL_RADIUS)
        prior[low, 2], precision[low, 2] = BALL_RADIUS, 40**2
        _clear_net(points, prior, precision)
    inside = (abs(points[:, 0]) <= HALF_WIDTH) & (abs(points[:, 1]) <= HALF_LENGTH)
    inside[:toss] = True
    points[inside, 2] = np.maximum(points[inside, 2], BALL_RADIUS)
    points[:, 2] = np.maximum(points[:, 2], -.74)
    return points, observed, fits


def _moving(t, uv, span):
    """Suppress stationary detections, but retain the apex of a toss and turns."""
    seen = np.flatnonzero(np.isfinite(uv[:, 0]))
    moving = np.zeros(len(t), dtype=bool)
    stamps = t[seen]
    for i in seen:
        a, b = np.searchsorted(stamps, [t[i]-.16, t[i]+.161])
        if b-a >= 3 and np.linalg.norm(np.ptp(uv[seen[a:b]], axis=0)) > .045*span:
            moving[i] = True
    return moving


def _write_track(group, t, points, observed, fits, toss):
    # Cut implausible transitions, including re-acquisition in a different
    # part of the frame. Do not connect off-court distractors to a new rally.
    jump = np.linalg.norm(np.diff(points, axis=0), axis=1) > 22*np.diff(t) + .025
    outside = (abs(points[:, 0]) > 2.6) | (abs(points[:, 1]) > 4.2) | (points[:, 2] > 2.9)
    off = ((abs(points[:, 0]) > HALF_WIDTH+.10) | (abs(points[:, 1]) > HALF_LENGTH+.10))
    # A wide retrieval can be followed by a genuine return. Check whether
    # the track comes back over the table before calling it a departure.
    returns = np.minimum.accumulate(np.where(~off, t, np.inf)[::-1])[::-1]
    leaving = off & (returns-t > .65) & ((points[:, 2] < -.085) |
                (abs(points[:, 1]) > 3.65) | (abs(points[:, 0]) > 2.25))
    run, departed = None, None
    for j, (s, p) in enumerate(zip(group, points)):
        if leaving[j] and departed is None:
            departed = t[j]
        if not off[j] or fits[j] or j < toss:
            departed = None
        if departed is not None and t[j] - departed > .38:
            s["phase"] = "ended"
            run = None
            continue
        if outside[j] or not np.isfinite(p).all():
            s["phase"] = "outside"
            run = None
            continue
        if run is None or (j and jump[j-1]):
            run = s["frame"]
        if not observed[j]:
            kind = "bridge"
        elif fits[j] and np.linalg.norm(p-[s[k] for k in "xyz"]) < .10:
            kind = s["quality"]
        else:
            kind = "projected"
        s["display"] = dict(x=round(float(p[0]), 5), y=round(float(p[1]), 5),
                            z=round(float(p[2]), 5), kind=kind, run=run)
        s["phase"] = "outside" if departed is not None else "serve" if j < toss else "rally"


def present_ball(samples, camera, events):
    """Annotate a single shot, preserving the original evidence and fit fields."""
    for s in samples:
        s.update(display=None, phase="waiting" if camera else "uncalibrated")
    if not camera or not samples:
        return
    t, uv, xyz = _evidence(samples, camera)
    span = np.ptp(camera.corners[:, 0])
    moving = _moving(t, uv, span)
    seen = np.flatnonzero(moving | np.isfinite(xyz[:, 0]))
    if not len(seen):
        return
    # Do not bridge a camera cut, long occlusion, stopped play or PTS discontinuity.
    edge_returns = _edge_returns(t, uv, seen, samples, camera)
    gaps = np.diff(t[seen]) > .245
    for i in np.flatnonzero(gaps):
        if tuple(seen[i:i+2]) in edge_returns:
            gaps[i] = False
    cut = np.cumsum(np.r_[0, np.diff(t) > .14])
    groups = np.split(seen, np.flatnonzero(gaps | (np.diff(cut[seen]) != 0)) + 1)
    valid_events = {e["frame"]: e for e in events if e["x"] is not None and e["y"] is not None}
    for indices in groups:
        lo, hi = indices[0], indices[-1]+1
        if len(indices) < 3:
            continue
        group = samples[lo:hi]
        contacts = [valid_events[s["frame"]] for s in group if s["frame"] in valid_events]
        if not contacts and not np.any(np.isfinite(xyz[lo:hi, 0])):
            # A jump between two stationary objects is not a new rally.
            steps = np.linalg.norm(np.diff(uv[indices], axis=0), axis=1)
            if len(indices) < 4 or steps.sum() - steps.max() < .055*span:
                continue
        hand = _opening_hand(camera, group, uv[lo:hi], contacts) if t[hi-1]-t[0] < .5 else None
        toss = len(group) if hand is not None else _toss(t[lo:hi], uv[lo:hi], span, contacts)
        returns = {(a-lo, b-lo): j-lo for (a, b), j in edge_returns.items() if lo <= a and b < hi}
        track = _solve_run(camera, group, t[lo:hi], uv[lo:hi], xyz[lo:hi], contacts, toss, returns, hand)
        _write_track(group, t[lo:hi], *track, toss)
        for a, b in returns:
            for s in group[a+1:b]:
                if s["display"]:
                    s["phase"] = "recovery"

    last = None
    for s in samples:
        if s["display"]:
            last = s
        elif s["phase"] == "ended":
            last = s
        elif last is not None and s["phase"] == "waiting":
            if last["phase"] == "ended" or s["t"] - last["t"] > .45:
                s["phase"] = "ended"
            else:
                edge = last["u"] is not None and not .09*camera.width < last["u"] < .91*camera.width
                s["phase"] = "outside" if edge or last["phase"] == "outside" else "lost"

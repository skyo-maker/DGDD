"""Derived viewing aids. Never infer a point winner or measure the display track."""
from bisect import bisect_left, bisect_right
from math import dist, isfinite

WATCH_VERSION = 2
MAX_FRAME_STEP = .14


def measure_flight(samples):
    """Mean path speed over supported intervals of a contact-constrained fit."""
    length = duration = 0.
    previous = None
    for s in samples:
        if not all(s.get(k) is not None and isfinite(s[k]) for k in ("t", "x", "y", "z")):
            previous = None
            continue
        a, previous = previous, s
        if (a is None or a["frame"] + 1 != s["frame"] or a.get("shot") != s.get("shot")
                or a.get("segment") != s.get("segment") or not 0 < s["t"] - a["t"] <= MAX_FRAME_STEP):
            continue
        length += dist((a["x"], a["y"], a["z"]), (s["x"], s["y"], s["z"]))
        duration += s["t"] - a["t"]
    return dict(speed_kmh=3.6 * length / duration if duration else None)


def _flights(replay):
    samples = replay["samples"]
    for segment in replay.get("segments", ()):
        start, end = segment["start_frame"], segment["end_frame"]
        fitted = [s for s in samples[start:end + 1] if s.get("segment") == segment["id"]
                  and s["shot"] == segment["shot"]]
        metrics = measure_flight(fitted)
        if metrics["speed_kmh"] is not None:
            yield dict(shot=segment["shot"], segment=segment["id"], quality=segment["quality"],
                       start_frame=start, end_frame=end, contact_frame=segment["contact_frame"], **metrics)


def _rallies(replay):
    """Group candidate contacts within continuous shots. Keep singletons for review.

    Frame bounds include the serve and follow-through, but never overlap. A gap
    between rallies is intentionally left unassigned (e.g. collecting the ball).
    """
    samples = replay["samples"]
    times = [s["t"] for s in samples]
    contacts = {e["frame"] for e in replay["events"] if e["type"] == "bounce"}
    groups = []
    start = 0
    for stop in range(1, len(samples) + 1):
        if (stop < len(samples) and samples[stop]["shot"] == samples[start]["shot"]
                and 0 < times[stop] - times[stop - 1] <= MAX_FRAME_STEP):
            continue
        # Use a shorter separation only if the tracking state also suggests
        # stopped play. Brief occlusions and different fit ids are common mid-point.
        last = None
        ended = False
        for i in range(start, stop):
            ended |= samples[i].get("phase") == "ended"
            if samples[i]["frame"] not in contacts:
                continue
            if last is None or times[i] - times[last] > (1.15 if ended else 1.8):
                groups.append([i, i, start, stop])
            else:
                groups[-1][1] = i
            last, ended = i, False
        start = stop
    for j, (first, last, lo, hi) in enumerate(groups):
        # Split overlapping handles halfway through the inter-contact interval.
        if j and groups[j - 1][1] >= lo:
            lo = bisect_left(times, (times[groups[j - 1][1]] + times[first]) / 2, lo, first + 1)
        if j + 1 < len(groups) and groups[j + 1][0] < hi:
            hi = bisect_left(times, (times[last] + times[groups[j + 1][0]]) / 2, last + 1, hi)
        left = bisect_left(times, times[first] - 1.0, lo, first)
        right = bisect_right(times, times[last] + 1.25, last + 1, hi) - 1
        yield dict(start_frame=samples[left]["frame"], end_frame=samples[right]["frame"],
                   shot=samples[first]["shot"])


def analyze_watch(replay):
    return dict(version=WATCH_VERSION, rallies=list(_rallies(replay)), flights=list(_flights(replay)))

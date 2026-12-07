"""Unit tests for NB01 safety valve, deduplication, and physical invariants."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PINGPANG_DIR = ROOT / "participant" / "pingpang"
if str(PINGPANG_DIR) not in sys.path:
    sys.path.insert(0, str(PINGPANG_DIR))

from eval_cv import ensure_cv2_stub  # noqa: E402

ensure_cv2_stub()

from core.types import Landing  # noqa: E402
from participant.event_logic import BallPoint, infer_events, sanitize_and_dedup_events  # noqa: E402


def test_right_open_bounds_and_invalid_filtering() -> None:
    width, height, n_frames = 1266, 720, 100
    events = [
        Landing(0, float(width), float(height)),
        Landing(5, math.nextafter(float(width), float(width) + 10.0), -3.5),
        Landing(10, float("nan"), 100.0),
        Landing(12, 500.0, float("inf")),
        Landing(-1, 500.0, 300.0),
        Landing(n_frames, 500.0, 300.0),
        Landing(20, -0.001, math.nextafter(float(height), float(height) + 10.0)),
    ]
    cleaned = sanitize_and_dedup_events(events, width, height, n_frames)
    assert [e.frame_id for e in cleaned] == [0, 5, 20], cleaned
    for e in cleaned:
        assert math.isfinite(e.x) and math.isfinite(e.y)
        assert 0.0 <= e.x < width, f"x out of [0, {width}): {e.x}"
        assert 0.0 <= e.y < height, f"y out of [0, {height}): {e.y}"
        assert 0 <= e.frame_id < n_frames


def test_neighbor_deduplication_prefers_higher_score() -> None:
    events = [
        Landing(10, 500.0, 400.0),   # lower score
        Landing(11, 520.0, 410.0),   # higher score within |df|<=1 and dist<=50
        Landing(11, 700.0, 400.0),   # distant (>50px), keep!
        Landing(13, 520.0, 410.0),   # |df|=2 from 11, keep!
    ]
    scores = [10.0, 25.0, 15.0, 12.0]
    cleaned = sanitize_and_dedup_events(events, 1920, 1080, 100, scores=scores)
    assert [(e.frame_id, e.x, e.y) for e in cleaned] == [
        (11, 520.0, 410.0),
        (11, 700.0, 400.0),
        (13, 520.0, 410.0),
    ], cleaned


def test_physical_counterexamples_and_scaling() -> None:
    for width, height in [(1920, 1080), (1280, 720), (1266, 720)]:
        points = []
        for f in range(16):
            t = f - 6.25
            x = 1000 + 18 * t
            y = 480 + 40 * t - 30 * max(t, 0) + t * t
            points.append(BallPoint(f, x * width / 1920, y * height / 1080, 1.0))
        events = infer_events(points, width, height, 16)
        assert len(events) == 1, events
        e = events[0]
        assert abs(e.frame_id - 7) <= 1
        assert abs(e.x - 1000 * width / 1920) < 15
        assert abs(e.y - 480 * height / 1080) < 15
        assert 0.0 <= e.x < width and 0.0 <= e.y < height

    assert infer_events([], 1920, 1080, 0) == []
    assert infer_events([BallPoint(0, 1, 1, 1), BallPoint(1, 2, 4, 1)], 1920, 1080, 2) == []

    points = [BallPoint(i, float(x), float(y), 1.0) for i, (x, y) in enumerate(
        [(20, 10), (30, 20), (40, 30), (50, 20), (60, 10),
         (70, 20), (80, 30), (90, 20), (100, 10)]
    )]
    events = infer_events(points, 1266, 720, len(points))
    assert [p.frame_id for p in events] == [2, 6], events
    racket = [BallPoint(0, 10, 10, 1.0), BallPoint(1, 20, 20, 1.0), BallPoint(2, 10, 10, 1.0)]
    assert infer_events(racket, 1266, 720, 3) == []


def test_nb02_nb03_nb04_switches() -> None:
    # NB02: round_delta quantization
    pts = []
    for f in range(16):
        t = f - 6.25
        pts.append(BallPoint(f, 1000 + 18 * t, 480 + 40 * t - 30 * max(t, 0) + t * t, 1.0))
    ev_ceil = infer_events(pts, 1920, 1080, 16, config={"frame_round_mode": "ceil"})
    ev_r0 = infer_events(pts, 1920, 1080, 16, config={"frame_round_mode": "round_delta", "frame_round_delta": 0.0})
    ev_r3 = infer_events(pts, 1920, 1080, 16, config={"frame_round_mode": "round_delta", "frame_round_delta": 0.35})
    assert len(ev_ceil) == 1 and ev_ceil[0].frame_id == 7
    assert len(ev_r0) == 1 and ev_r0[0].frame_id == 6
    assert len(ev_r3) == 1 and ev_r3[0].frame_id == 7

    # NB03: missing 1 frame right next to contact (frame 5 missing around t0=6.25)
    pts_gap = [p for p in pts if p.frame_id != 5]
    ev_adapt = infer_events(pts_gap, 1920, 1080, 16, config={"use_adaptive_window": True, "k_side_max": 3, "max_side_span": 4.0})
    assert len(ev_adapt) == 1 and abs(ev_adapt[0].frame_id - 7) <= 1, ev_adapt

    # NB04: WLS + IRLS + LOO tolerates mild single-frame spike (<90px so clean_trajectory_outliers preserves it)
    pts_mild_spike = [
        BallPoint(p.frame_id, p.x + (55.0 if p.frame_id == 4 else 0.0), p.y - (35.0 if p.frame_id == 4 else 0.0), 0.60 if p.frame_id == 4 else 0.98)
        for p in pts
    ]
    ev_wls = infer_events(
        pts_mild_spike, 1920, 1080, 16,
        config={"min_point_confidence": 0.58, "use_wls_irls": True, "use_loo_outlier": True, "use_adaptive_window": True},
    )
    assert len(ev_wls) == 1 and abs(ev_wls[0].frame_id - 7) <= 1, ev_wls


def main() -> int:
    test_right_open_bounds_and_invalid_filtering()
    test_neighbor_deduplication_prefers_higher_score()
    test_physical_counterexamples_and_scaling()
    test_nb02_nb03_nb04_switches()
    print("NB01-NB04 safety valve, deduplication, and physical unit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit tests for P1 trajectory & physics modules (NB10-NB18, NB20, NB26)."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PINGPANG_DIR = ROOT / "participant" / "pingpang"
if str(PINGPANG_DIR) not in sys.path:
    sys.path.insert(0, str(PINGPANG_DIR))

from eval_cv import ensure_cv2_stub  # noqa: E402

ensure_cv2_stub()

from participant.event_logic import BallPoint, _solve_window_fit, infer_events  # noqa: E402
from participant.trajectory_viterbi import (  # noqa: E402
    build_static_distractor_map,
    detect_dp_bridge_proposals,
    reconstruct_viterbi_trajectory,
)


def test_nb10_nb11_viterbi_and_static_distractor() -> None:
    obs = defaultdict(list)
    # Build smooth trajectory with a bounce at f=10 and a +220px spike at f=8 + a static distractor at (200, 900)
    for f in range(20):
        t = f - 10.0
        x = 600.0 + 25.0 * t
        y = 500.0 + 30.0 * t - 32.0 * max(t, 0.0) + 1.5 * t * t
        cands = [(x, y, 0.92)]
        if f == 8:
            cands.append((x + 220.0, y + 180.0, 0.99))  # bright spike!
        if f < 15:
            cands.append((200.0 + (f % 2), 900.0, 0.98))  # static ball bowl
        obs[f].append((1, cands))

    dmap = build_static_distractor_map(obs, cell_px=6.0, min_static_frames=8)
    assert len(dmap) > 0
    pts = reconstruct_viterbi_trajectory(obs, 20, {"use_static_distractor_map": True})
    by_f = {p.frame_id: p for p in pts}
    assert 8 in by_f and abs(by_f[8].x - (600.0 - 50.0)) < 10.0, f"Spike leaked at f=8: {by_f[8]}"
    assert all(p.x > 300.0 for p in pts), "Static distractor leaked into trajectory"


def test_nb12_dp_occlusion_bridge() -> None:
    # Bounce at f=10.25 with frames 9, 10, 11 completely occluded!
    pts = []
    for f in range(21):
        if f in (9, 10, 11):
            continue
        t = f - 10.25
        x = 900.0 + 20.0 * t
        y = 520.0 + 35.0 * t - 36.0 * max(t, 0.0) + 1.5 * t * t
        pts.append([float(f), x, y, 1.0])
    arr = np.asarray(pts, dtype=float)
    props = detect_dp_bridge_proposals(arr, 1.5, 21)
    assert any(abs(p[1] - 10.25) <= 0.75 and abs(p[2] - 900.0) < 20.0 for p in props), props


def test_nb14_fps_invariance() -> None:
    # 25fps vs 50fps physical equivalence
    pts25 = []
    for f in range(16):
        t = f - 6.25
        pts25.append(BallPoint(f, 1000.0 + 18.0 * t, 480.0 + 40.0 * t - 30.0 * max(t, 0.0) + t * t, 1.0))
    pts50 = []
    for f in range(32):
        t = f * 0.5 - 6.25
        pts50.append(BallPoint(f, 1000.0 + 18.0 * t, 480.0 + 40.0 * t - 30.0 * max(t, 0.0) + t * t, 1.0))
    cfg = {"use_physical_time": True, "frame_round_mode": "round_delta", "frame_round_delta": 0.15}
    e25 = infer_events(pts25, 1920, 1080, 16, config=cfg, fps=25.0)
    e50 = infer_events(pts50, 1920, 1080, 32, config=cfg, fps=50.0)
    assert len(e25) == 1 and len(e50) == 1
    assert abs(e50[0].frame_id - 2 * e25[0].frame_id) <= 1, (e25, e50)


def test_nb16_dual_kink_counter_hit() -> None:
    # Bounce at t=7.5 followed immediately by sharp tight counter-hit at t=8.5 (dt2=1.0)
    pts = []
    for f in range(16):
        t = f - 7.5
        x = 900.0 - 25.0 * t + 55.0 * max(t - 1.0, 0.0)
        y = 450.0 + 30.0 * t - 28.0 * max(t, 0.0) + 18.0 * max(t - 1.0, 0.0) + 1.5 * t * t
        pts.append(BallPoint(f, x, y, 1.0))
    ev_off = infer_events(pts, 1920, 1080, 16, config={"use_dual_kink_bic": False})
    ev_on = infer_events(pts, 1920, 1080, 16, config={"use_dual_kink_bic": True})
    assert len(ev_off) == 0, f"Expected single-kink to fail: {ev_off}"
    assert len(ev_on) == 1 and abs(ev_on[0].frame_id - 8) <= 1, ev_on


def test_nb17_nb20_boundary_and_serve_toss() -> None:
    # Clipped bounce at frame 1 (observations start at frame 2)
    pts_clip = []
    for f in range(2, 12):
        t = f - 1.5
        pts_clip.append(BallPoint(f, 950.0 + 18.0 * t, 500.0 - 20.0 * t + 1.5 * t * t, 1.0))
    ev_clip = infer_events(pts_clip, 1920, 1080, 12, config={"use_boundary_extrapolation": True})
    assert len(ev_clip) == 1 and ev_clip[0].frame_id <= 2, ev_clip

    # Vertical serve toss should be rejected by serve_toss_guard
    pts_toss = []
    for f in range(16):
        t = f - 6.25
        pts_toss.append(BallPoint(f, 900.0 + 1.5 * t, 550.0 + 10.0 * t - 38.0 * max(t, 0.0) + 1.5 * t * t, 1.0))
    ev_toss = infer_events(pts_toss, 1920, 1080, 16, config={"use_serve_toss_guard": True})
    assert ev_toss == [], ev_toss


def test_nb26_solve_equivalence() -> None:
    t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    sub = np.column_stack([
        t + 10.0,
        1000.0 + 18.0 * t,
        480.0 + 40.0 * t - 30.0 * np.maximum(t, 0.0) + t * t,
        np.ones_like(t),
    ])
    fit_solve, err_solve, _ = _solve_window_fit(sub, 10.0, 4.0, 1.5, False, 0.45, 3.0, 3, 4.0)
    design = np.column_stack([np.ones_like(t), t, np.maximum(t, 0.0), t * t])
    aug = np.vstack([design, [0.0, 0.0, 0.0, 4.0]])
    tgt = np.vstack([sub[:, 1:3], [0.0, 4.0 * 1.5]])
    fit_lstsq = np.linalg.lstsq(aug, tgt, rcond=None)[0]
    assert float(np.max(np.abs(fit_solve - fit_lstsq))) < 1e-6


def main() -> int:
    test_nb10_nb11_viterbi_and_static_distractor()
    test_nb12_dp_occlusion_bridge()
    test_nb14_fps_invariance()
    test_nb16_dual_kink_counter_hit()
    test_nb17_nb20_boundary_and_serve_toss()
    test_nb26_solve_equivalence()
    print("P1 trajectory & physics unit tests (NB10-NB20, NB26) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

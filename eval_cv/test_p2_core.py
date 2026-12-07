"""Unit tests for P2 Core modules: NB25, NB26, NB27, NB32, NB33, NB34."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub

ensure_cv2_stub()

from participant.event_logic import BallPoint, infer_events
from participant.inpaint_net import MAX_INPAINT_GAP, TrajectoryInpaintNet, physics_inpaint_short_gaps
from participant.light_runtime import LightModelRunner
from participant.rally_grammar import (
    GrammarCandidate,
    classify_invalid_event,
    decode_rally_grammar,
)


def _table_poly():
    return np.array([[550.0, 460.0], [1370.0, 460.0], [1420.0, 740.0], [500.0, 740.0]], dtype=np.float32)


def test_nb25_light_runtime() -> None:
    net = TrajectoryInpaintNet(in_ch=4, hidden=32)
    runner = LightModelRunner(net, prefer_cuda=False, cpu_threads=2)
    x = np.zeros((2, 4, 16), dtype=np.float32)
    xy, lv = runner.run_tensors(x)
    assert xy.shape == (2, 2, 16) and lv.shape == (2, 1, 16)
    st = runner.stats()
    assert st.calls == 1 and st.elapsed_ms < 250.0
    print(f"[PASS] test_nb25_light_runtime (device={st.device}, ms={st.elapsed_ms:.3f})")


def test_nb26_vectorized_fit_parity_and_speed() -> None:
    poly = _table_poly()
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    pts = []
    # Multi-bounce rally over 180 frames (~700 sliding windows)
    for f in range(180):
        # Bounces at f=30, 80, 130
        b_seg = min([(abs(f - bf), bf) for bf in (30, 80, 130)])[1]
        dt = f - b_seg
        x = 640.0 + 4.8 * f
        y = 610.0 - 20.0 * abs(dt) + 1.5 * (dt * dt) if abs(dt) <= 14 else 400.0 + 1.5 * ((f % 20) - 10) ** 2
        pts.append(BallPoint(f, x, y, 0.95))

    base_cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))
    cfg_scalar = dict(base_cfg, use_vectorized_fit=False)
    cfg_vec = dict(base_cfg, use_vectorized_fit=True)

    t0 = time.perf_counter()
    ev_scalar = infer_events(pts, 1920, 1080, 180, tbox, poly, tbox[0][1], cfg_scalar)
    dt_scalar = (time.perf_counter() - t0) * 1000.0

    # Warm once then time vectorized path
    _ = infer_events(pts, 1920, 1080, 180, tbox, poly, tbox[0][1], cfg_vec)
    t1 = time.perf_counter()
    ev_vec = infer_events(pts, 1920, 1080, 180, tbox, poly, tbox[0][1], cfg_vec)
    dt_vec = (time.perf_counter() - t1) * 1000.0

    assert len(ev_scalar) == len(ev_vec) >= 3, f"Length mismatch: {len(ev_scalar)} vs {len(ev_vec)}"
    max_diff = max(
        max(abs(a.frame_id - b.frame_id), abs(a.x - b.x), abs(a.y - b.y))
        for a, b in zip(ev_scalar, ev_vec)
    )
    assert max_diff < 1e-6, f"Vectorized vs scalar parity failed: max_diff={max_diff}"
    speedup = dt_scalar / max(1e-3, dt_vec)
    print(f"[PASS] test_nb26_vectorized_fit_parity_and_speed (max_diff={max_diff:.2e}, scalar={dt_scalar:.2f}ms, vec={dt_vec:.2f}ms, x{speedup:.1f})")


def test_nb27_inpaint_short_gap_and_hard_cap() -> None:
    assert MAX_INPAINT_GAP == 5
    # Parabolic bounce at f=30 with 3 missing frames around peak (f=29, 30, 31)
    true_pts = {f: (700.0 + 14.0 * (f - 30), 610.0 - 18.0 * abs(f - 30) + 1.5 * ((f - 30) ** 2)) for f in range(15, 46)}
    obs_short = [BallPoint(f, *true_pts[f], 0.94) for f in range(15, 46) if f not in (29, 30, 31)]
    filled = physics_inpaint_short_gaps(obs_short, n_frames=60, max_gap=5, gravity=1.5)
    f_map = {p.frame_id: p for p in filled}
    assert all(k in f_map for k in (29, 30, 31)), "Expected 3-frame gap to be repaired"
    # Uncertainty confidence must be strictly below real 0.94 confidence
    assert all(f_map[k].confidence < 0.94 for k in (29, 30, 31))

    # Hard cap check: 6-frame gap MUST NOT be filled (even if caller passes max_gap=9)
    obs_long = [BallPoint(f, *true_pts[f], 0.94) for f in range(15, 46) if not (28 <= f <= 33)]
    filled_long = physics_inpaint_short_gaps(obs_long, n_frames=60, max_gap=9, gravity=1.5)
    assert len(filled_long) == len(obs_long), "Hard cap violated: >5-frame gap must NOT be synthesized"
    print("[PASS] test_nb27_inpaint_short_gap_and_hard_cap (gap=3 filled, gap=6 strictly blocked)")


def test_nb32_soft_hmm_same_side_hit_vs_long_gap() -> None:
    poly = _table_poly()
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    pts = np.asarray([[float(f), 700.0 + 5.0 * f, 590.0, 0.95] for f in range(100)], dtype=float)

    # Same-side pair (A then A after 4 frames, close in space -> must suppress trailing HIT)
    # Plus another same-side A at f=60 (dt=26 frames later across rally -> must KEEP!)
    cands = [
        GrammarCandidate(0, 18.0, 34.0, 34.0, 1180.0, 560.0, 10.0, 16.0, 0.0, -32.0, 32.0, 0.8, 40.0),
        GrammarCandidate(1, 9.5, 38.0, 38.0, 1210.0, 540.0, 11.0, -14.0, -4.0, -22.0, 22.0, 1.5, 30.0),
        GrammarCandidate(2, 16.0, 62.0, 62.0, 1160.0, 580.0, 9.0, 15.0, 0.0, -30.0, 30.0, 1.0, 45.0),
    ]
    kept, decs = decode_rally_grammar(cands, pts, tbox, poly, tbox[0][1], {})
    kept_frames = [round(c.t0_equiv) for c in kept]
    assert kept_frames == [34, 62], f"Expected [34, 62], got {kept_frames} ({decs})"
    print(f"[PASS] test_nb32_soft_hmm_same_side_hit_vs_long_gap (kept={kept_frames})")


def test_nb33_missing_half_rescue() -> None:
    poly = _table_poly()
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    # Construct rally with strong bounce on half A at f=15, weak bounce on half B at f=38 (jump=11 < 15),
    # and strong bounce on half A at f=62 -> NB33 must rescue f=38!
    pts = []
    for f in range(5, 75):
        if f <= 26:
            dt = f - 15
            x, y = 720.0 + 18.0 * dt, 620.0 - 16.0 * abs(dt) + 1.4 * dt * dt
        elif f <= 50:
            dt = f - 38
            # Weak impulse: jump = 11.0 px (misses global min_jump=15.0, rescued by NB33!)
            x, y = 1180.0 - 16.0 * dt, 580.0 - 5.5 * abs(dt) + 1.2 * dt * dt
        else:
            dt = f - 62
            x, y = 740.0 + 14.0 * dt, 610.0 - 17.0 * abs(dt) + 1.4 * dt * dt
        pts.append(BallPoint(f, x, y, 0.95))

    base_cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))
    ev_off = infer_events(pts, 1920, 1080, 80, tbox, poly, tbox[0][1], dict(base_cfg, use_grammar_half_rescue=False))
    ev_on = infer_events(pts, 1920, 1080, 80, tbox, poly, tbox[0][1], dict(base_cfg, use_grammar_half_rescue=True))
    f_off = [e.frame_id for e in ev_off]
    f_on = [e.frame_id for e in ev_on]
    assert len(f_off) == 2 and any(36 <= f <= 40 for f in f_on) and len(f_on) == 3, (
        f"NB33 missing-half rescue failed: off={f_off}, on={f_on}"
    )
    print(f"[PASS] test_nb33_missing_half_rescue (off={f_off} -> rescued={f_on})")


def test_nb34_invalid_subclassifier() -> None:
    poly = _table_poly()
    tbox = np.array([550.0, 460.0, 1370.0, 740.0])

    # 1. Net cord exactly on horizontal midline (x=960) with horizontal speed drop > 55%
    c_net = GrammarCandidate(0, 8.0, 20.0, 20.0, 960.0, 580.0, 16.0, 8.0, -11.0, -18.0, 18.0, 4.2, 100.0)
    res_net = classify_invalid_event(c_net, None, tbox, poly)
    assert res_net["invalid_type"] == "net_cord" and res_net["net_prob"] > 0.65

    # 2. Damped double bounce 9 frames after previous strong bounce on same side
    c_prev = GrammarCandidate(0, 18.0, 15.0, 15.0, 750.0, 580.0, 12.0, 18.0, 0.0, -34.0, 34.0, 1.0, 80.0)
    c_dbl = GrammarCandidate(1, 5.0, 24.0, 24.0, 790.0, 600.0, 4.0, 6.0, -0.5, -13.0, 13.0, 1.5, 70.0)
    res_dbl = classify_invalid_event(c_dbl, c_prev, tbox, poly)
    assert res_dbl["invalid_type"] == "double_bounce" and res_dbl["double_bounce_prob"] > 0.65

    # 3. Normal bounce away from net & on interior
    c_good = GrammarCandidate(0, 16.0, 15.0, 15.0, 720.0, 590.0, 12.0, 16.0, -0.5, -30.0, 30.0, 0.8, 90.0)
    res_good = classify_invalid_event(c_good, None, tbox, poly)
    assert res_good["is_invalid_prob"] < 0.25
    print(f"[PASS] test_nb34_invalid_subclassifier (net={res_net['net_prob']:.2f}, dbl={res_dbl['double_bounce_prob']:.2f}, good={res_good['is_invalid_prob']:.2f})")


def main() -> None:
    test_nb25_light_runtime()
    test_nb26_vectorized_fit_parity_and_speed()
    test_nb27_inpaint_short_gap_and_hard_cap()
    test_nb32_soft_hmm_same_side_hit_vs_long_gap()
    test_nb33_missing_half_rescue()
    test_nb34_invalid_subclassifier()
    print("ALL P2 SPRINT-1 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()

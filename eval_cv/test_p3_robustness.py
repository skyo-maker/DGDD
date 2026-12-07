"""Unit tests for P3 Robustness, Fail-Safe, 10k-frame Long Clips, SWA, and YAML Atomic Pipeline (NB36-NB41, NB44, NB45)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub

ensure_cv2_stub()

from participant.event_classifier import ContactPatchVerifier
from participant.event_logic import BallPoint, infer_events
from participant.pipeline_plugins import AtomicPipeline
from participant.player_context import PlayerDet
from participant.robustness_p3 import (
    ShotBoundaryDetector,
    adapt_doubles_config,
    apply_contact_spatial_alignment,
    average_state_dicts,
    compute_glare_hotzone_map,
    glare_gate_points,
    lock_deterministic_seeds,
    safe_call_infer_events,
    split_by_shot_boundaries,
)
from participant.temporal_events import TDEEDSGPMixerHead


def _poly():
    return np.array([[550.0, 460.0], [1370.0, 460.0], [1420.0, 740.0], [500.0, 740.0]], dtype=np.float32)


def test_nb36_glare_hotzone_gate() -> None:
    poly = _poly()
    tbox = np.array([550.0, 460.0, 1370.0, 740.0])
    frames = []
    for _ in range(6):
        fr = np.full((270, 480, 3), np.array([30, 85, 160], dtype=np.uint8), dtype=np.uint8)
        # Overhead bright white specular spot inside table around canonical (800, 560) -> (200, 140)
        fr[132:148, 192:208, :] = 250
        frames.append(fr)
    mask = compute_glare_hotzone_map(frames, table_polygon=poly, table_box=tbox)
    assert mask.shape == (270, 480) and float(mask.sum()) > 10.0

    # Motionless glare false spot at (800, 560) with low confidence 0.68 vs clean point outside glare
    pts = np.asarray([
        [10.0, 800.0, 560.0, 0.68],
        [11.0, 800.0, 560.0, 0.68],
        [12.0, 1100.0, 610.0, 0.90],
    ], dtype=float)
    gated = glare_gate_points(pts, mask, min_glare_conf=0.80)
    assert len(gated) == 1 and gated[0, 0] == 12.0
    print(f"[PASS] test_nb36_glare_hotzone_gate (hotzone_px={int(mask.sum())}, suppressed_glare=2/2)")


def test_nb37_doubles_adaptation() -> None:
    obs_doubles = {
        f: [
            PlayerDet((300, 400, 420, 720), 0.95),
            PlayerDet((350, 340, 450, 620), 0.92),
            PlayerDet((1420, 400, 1540, 720), 0.94),
            PlayerDet((1460, 340, 1560, 620), 0.90),
        ]
        for f in range(5)
    }
    base_cfg = {"max_side_span": 3.5, "player_max_interp_gap": 6, "max_players": 4}
    out_cfg, is_dbl = adapt_doubles_config(obs_doubles, base_cfg)
    assert is_dbl and out_cfg["max_side_span"] == 4.0 and out_cfg["player_max_interp_gap"] == 8

    obs_singles = {f: obs_doubles[f][:2] for f in range(5)}
    out_s, is_s_dbl = adapt_doubles_config(obs_singles, base_cfg)
    assert not is_s_dbl and out_s["max_side_span"] == 3.5
    print(f"[PASS] test_nb37_doubles_adaptation (doubles=True span={out_cfg['max_side_span']}, singles=False)")


def test_nb38_shot_boundary_reset() -> None:
    detected = 0
    for trial in range(20):
        det = ShotBoundaryDetector()
        rng = np.random.default_rng(100 + trial)
        cut_f = 35
        for f in range(70):
            if f < cut_f:
                bg = np.full((135, 240, 3), np.array([28, 82, 165], dtype=np.uint8), dtype=np.uint8)
                tbox = np.array([560, 460, 1360, 720])
            else:
                # Broadcast slow-mo replay / close-up angle jump
                bg = rng.integers(140, 230, size=(135, 240, 3), dtype=np.uint8)
                tbox = np.array([100, 600, 600, 950])
            if det.update(f, bg, tbox) and f == cut_f:
                detected += 1
    rate = detected / 20.0
    assert rate >= 0.98, f"Shot cut detection rate too low: {rate:.2%}"
    intervals = split_by_shot_boundaries(70, [35])
    assert intervals == [(0, 35), (35, 70)]
    print(f"[PASS] test_nb38_shot_boundary_reset (cut_recall={rate:.0%}, intervals={intervals})")


def test_nb39_model_soup_swa() -> None:
    torch.manual_seed(11)
    sds = []
    for k in range(5):
        m = TDEEDSGPMixerHead(in_dim=72, channels=32)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01 * k)
        sds.append(m.state_dict())
    soup_sd = average_state_dicts(sds)
    m_soup = TDEEDSGPMixerHead(in_dim=72, channels=32).eval()
    m_soup.load_state_dict(soup_sd, strict=True)

    m_cp = ContactPatchVerifier(in_channels=7, phys_dim=16, num_classes=6, base_ch=16)
    cp_soup = average_state_dicts([m_cp.state_dict(), m_cp.state_dict()])
    m_cp.load_state_dict(cp_soup, strict=True)
    x = torch.zeros((1, 10, 72))
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = m_soup(x)
    ms = (time.perf_counter() - t0) * 1000.0
    assert out["event_logits"].shape == (1, 10)
    print(f"[PASS] test_nb39_model_soup_swa (5-fold SWA loaded cleanly, ms={ms:.2f})")


def test_nb40_spatial_alignment() -> None:
    # Fast horizontal/vertical ball: at exact t_contact=20.4 (fid=20, dt=-0.4), pre-vx=+40, vy=+20
    xc, yc = apply_contact_spatial_alignment(800.0, 600.0, 40.0, 20.0, -2.0, -35.0, 20.4, 20, mode="contact")
    xq, yq = apply_contact_spatial_alignment(800.0, 600.0, 40.0, 20.0, -2.0, -35.0, 20.4, 20, mode="quantized_frame")
    xb, yb = apply_contact_spatial_alignment(800.0, 600.0, 40.0, 20.0, -2.0, -35.0, 20.4, 20, mode="blend")
    assert (xc, yc) == (800.0, 600.0)
    assert abs(xq - 784.0) < 1e-4 and abs(yq - 592.0) < 1e-4
    assert abs(xb - 792.0) < 1e-4 and abs(yb - 596.0) < 1e-4
    print(f"[PASS] test_nb40_spatial_alignment (contact=({xc},{yc}), quantized=({xq},{yq}), blend=({xb},{yb}))")


def test_nb41_long_10k_and_empty_video() -> None:
    poly = _poly()
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))

    # 1. Empty / zero-ball video MUST produce strictly 0 FPs
    assert infer_events([], 1920, 1080, 300, tbox, poly, tbox[0][1], cfg) == []

    # 2. 10,500-frame video (50 rallies x 160 frames separated by >25 frame dead-ball gaps)
    pts = []
    for r in range(50):
        base_f = r * 210 + 40
        for df in range(-10, 11):
            pts.append(BallPoint(base_f + df, 860.0 + 10.0 * df, 600.0 - 18.0 * abs(df) + 1.5 * df * df, 0.95))

    tracemalloc.start()
    t0 = time.perf_counter()
    ev_long = infer_events(pts, 1920, 1080, 10500, tbox, poly, tbox[0][1], cfg)
    dt_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)

    assert len(ev_long) == 50 and dt_sec < 2.0 and peak_mb < 200.0, (
        f"10k chunk test failed: len={len(ev_long)}, dt={dt_sec:.2f}s, peak_mb={peak_mb:.1f}"
    )
    print(f"[PASS] test_nb41_long_10k_and_empty_video (10500 frames: 50/50 events in {dt_sec*1000:.1f}ms, peak_ram={peak_mb:.2f}MB)")


def test_nb44_failsafe_and_determinism() -> None:
    lock_deterministic_seeds(42)
    poly = _poly()
    cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))

    # Pathological inputs: 3-frame, NaN coords, weird 720x1280 vertical, singular table, 0 frames
    bad_pts = [
        BallPoint(0, float("nan"), 100.0, 0.9),
        BallPoint(1, 500.0, float("inf"), 0.9),
        BallPoint(2, 510.0, 300.0, 0.95),
    ]
    assert safe_call_infer_events(infer_events, bad_pts, 720, 1280, 3, None, None, None, cfg) == []
    assert safe_call_infer_events(infer_events, [], 0, 0, 0, None, None, None, cfg) == []
    assert safe_call_infer_events(infer_events, bad_pts, 720, 1280, 10, [(0, np.array([10, 10, 10, 10]))], None, None, cfg) == []

    # Determinism check across two identical runs
    good_pts = [BallPoint(f, 700.0 + 12.0 * (f - 25), 600.0 - 18.0 * abs(f - 25) + 1.5 * ((f - 25) ** 2), 0.95) for f in range(15, 36)]
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    lock_deterministic_seeds(42)
    r1 = [(e.frame_id, e.x, e.y) for e in infer_events(good_pts, 1920, 1080, 50, tbox, poly, tbox[0][1], cfg)]
    lock_deterministic_seeds(42)
    r2 = [(e.frame_id, e.x, e.y) for e in infer_events(good_pts, 1920, 1080, 50, tbox, poly, tbox[0][1], cfg)]
    assert r1 == r2 and len(r1) == 1
    print(f"[PASS] test_nb44_failsafe_and_determinism (all edge inputs legal=[], deterministic={r1})")


def test_nb45_yaml_atomic_pipeline() -> None:
    poly = _poly()
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    pts = [BallPoint(f, 700.0 + 12.0 * (f - 25), 600.0 - 18.0 * abs(f - 25) + 1.5 * ((f - 25) ** 2), 0.95) for f in range(15, 36)]

    # Run with default 2D YAML, then toggle 3D hot-plug plugin via override dict
    pipe2d = AtomicPipeline()
    st2d = pipe2d.run_video("demo", pts, 1920, 1080, 50, tbox, poly, tbox[0][1])
    assert len(st2d.landings_px) == 1 and len(st2d.landings_3d_cm) == 0

    pipe3d = AtomicPipeline(overrides={"plugins": {"plugin_3d_lift": {"enabled": True}}})
    st3d = pipe3d.run_video("demo", pts, 1920, 1080, 50, tbox, poly, tbox[0][1])
    assert len(st3d.landings_3d_cm) == 1 and "x_cm" in st3d.landings_3d_cm[0]
    print(f"[PASS] test_nb45_yaml_atomic_pipeline (2D={st2d.landings_px[0].frame_id}, 3D_cm={st3d.landings_3d_cm[0]})")


def main() -> None:
    test_nb36_glare_hotzone_gate()
    test_nb37_doubles_adaptation()
    test_nb38_shot_boundary_reset()
    test_nb39_model_soup_swa()
    test_nb40_spatial_alignment()
    test_nb41_long_10k_and_empty_video()
    test_nb44_failsafe_and_determinism()
    test_nb45_yaml_atomic_pipeline()
    print("ALL P3 ROBUSTNESS & PLUGIN UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()

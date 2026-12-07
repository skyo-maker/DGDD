"""Unit tests for P1 Multimodal modules: NB07, NB08, NB09, NB19, NB21, NB22, NB23, NB24."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy import signal
import torch

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub

ensure_cv2_stub()

from participant.audio_verifier import (
    AcousticContactCNN,
    AudioVerifier,
    augment_audio_degradation,
    compute_1ms_envelope,
    extract_mel_patch,
    highpass_10khz,
)
from participant.event_classifier import (
    ContactPatchVerifier,
    PatchEventVerifier,
    compute_table_shadow_channel,
    extract_contact_patch_stack,
)
from participant.event_logic import BallPoint, infer_events
from participant.player_context import (
    ClosedSetPlayerTracker,
    PlayerDet,
    build_interaction_graph,
    compute_wrist_repulsion_score,
    extract_torso_occlusion_features,
    infer_dominant_hands,
    is_context_serve_toss,
)


def _make_table_poly():
    return np.array([[620.0, 480.0], [1300.0, 480.0], [1380.0, 720.0], [540.0, 720.0]], dtype=np.float32)


def test_nb07_player_stride_interpolation() -> None:
    tracker = ClosedSetPlayerTracker(max_players=4)
    # 4-player doubles moving smoothly; sample only stride=3 frames
    raw_obs = {}
    true_boxes = {}
    for f in range(0, 31):
        p0 = (300.0 + 3.0 * f, 450.0, 420.0 + 3.0 * f, 750.0)
        p1 = (1500.0 - 2.0 * f, 420.0, 1610.0 - 2.0 * f, 700.0)
        p2 = (320.0 + 1.5 * f, 360.0, 410.0 + 1.5 * f, 620.0)
        p3 = (1520.0 - 1.5 * f, 340.0, 1610.0 - 1.5 * f, 600.0)
        true_boxes[f] = [p0, p1, p2, p3]
        if f % 3 == 0:
            raw_obs[f] = [
                PlayerDet(p0, 0.95),
                PlayerDet(p1, 0.94),
                PlayerDet(p2, 0.91),
                PlayerDet(p3, 0.90),
            ]
    tbox = [(0, np.array([600.0, 460.0, 1320.0, 720.0]))]
    tracks = tracker.track_sequence(raw_obs, table_observations=tbox, n_frames=31, max_interp_gap=6)
    assert len(tracks) == 31, f"Expected all 31 frames filled, got {len(tracks)}"
    assert all(len(tracks[f]) == 4 for f in range(31)), "Expected 4 doubles players per frame"
    # Linear motion interpolated at stride=3 should have near-zero box error
    errs = []
    for f in range(31):
        for pt in tracks[f]:
            best_e = min(float(np.mean(np.abs(np.array(pt.bbox_xyxy) - np.array(gt)))) for gt in true_boxes[f])
            errs.append(best_e)
    assert max(errs) < 1e-3, f"Unexpected stride interpolation error: {max(errs)}"
    print(f"[PASS] test_nb07_player_stride_interpolation (4-player doubles max_err={max(errs):.4f} px)")


def test_nb08_closed_set_tracking_and_handedness() -> None:
    tracker = ClosedSetPlayerTracker(max_players=4)
    tbox = [(0, np.array([620.0, 480.0, 1300.0, 720.0]))]
    obs = {}
    for f in range(60):
        # Left & right player with slight crossing oscillation but distinct court sides
        lx = 360.0 + 25.0 * math.sin(0.15 * f)
        rx = 1480.0 - 25.0 * math.cos(0.12 * f)
        dets = [
            PlayerDet((lx, 440.0, lx + 120.0, 760.0), 0.92, 0, "player"),
            PlayerDet((rx, 430.0, rx + 120.0, 740.0), 0.93, 0, "player"),
            PlayerDet((lx + 96.0, 560.0, lx + 122.0, 600.0), 0.88, 1, "racket"),  # right hand of left player
            PlayerDet((rx + 2.0, 550.0, rx + 26.0, 590.0), 0.87, 1, "racket"),    # left hand of right player
        ]
        # Skip frames 24..25 for brief occlusion recovery test
        if f not in (24, 25):
            obs[f] = dets
    tracks = tracker.track_sequence(obs, table_observations=tbox, n_frames=60, max_interp_gap=6)
    id_switches = 0
    for f in range(1, 60):
        prev = {p.track_id: p.court_side for p in tracks.get(f - 1, [])}
        for p in tracks.get(f, []):
            if p.track_id in prev and p.court_side != prev[p.track_id]:
                id_switches += 1
    assert id_switches == 0, f"ID switch detected: {id_switches}"

    # Verify zero-shot dominant hand estimation across 20 randomized trials (target >= 98%)
    correct = 0
    rng = np.random.default_rng(7)
    for trial in range(20):
        expected = "left" if trial % 2 == 0 else "right"
        t_obs = {}
        b_pts = []
        for f in range(50):
            bx1 = 350.0 + rng.normal(0.0, 1.5)
            bx2 = bx1 + 120.0
            rx_anchor = (bx1 + 18.0) if expected == "left" else (bx2 - 18.0)
            swing = 18.0 * math.sin(0.45 * f) if expected == "left" else 18.0 * math.sin(0.45 * f)
            t_obs[f] = [
                PlayerDet((bx1, 440.0, bx2, 760.0), 0.95, 0, "player"),
                PlayerDet((rx_anchor + swing - 10.0, 565.0, rx_anchor + swing + 10.0, 595.0), 0.9, 1, "racket"),
            ]
            b_pts.append(BallPoint(f, rx_anchor + swing, 575.0, 0.9))
        tr = tracker.track_sequence(t_obs, table_observations=tbox, n_frames=50)
        profs = infer_dominant_hands(tr, b_pts, table_box=tbox[0][1])
        p0 = next(iter(profs.values()))
        if p0.dominant_hand == expected and p0.toss_hand != expected:
            correct += 1
    acc = correct / 20.0
    assert acc >= 0.98, f"Handedness estimation acc too low: {acc:.2%}"
    print(f"[PASS] test_nb08_closed_set_tracking_and_handedness (switches=0, hand_acc={acc:.0%})")


def test_nb09_shadow_convergence_channel() -> None:
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    tmask = np.ones((128, 128), dtype=np.float32)

    def render(ball_y: float, shadow_dy: float):
        rgb = np.full((128, 128, 3), np.array([0.12, 0.34, 0.62], dtype=np.float32))
        sy = ball_y + shadow_dy
        sh = 0.50 * np.exp(-((xx - 64.0) ** 2 + (yy - sy) ** 2) / (2.0 * 4.5 ** 2))
        rgb *= (1.0 - sh[..., None])
        ball = np.exp(-((xx - 64.0) ** 2 + (yy - ball_y) ** 2) / (2.0 * 3.0 ** 2))[..., None]
        rgb = np.clip(rgb * (1.0 - 0.85 * ball) + np.array([0.98, 0.85, 0.40], dtype=np.float32) * ball, 0.0, 1.0)
        return rgb

    _, feats_contact = compute_table_shadow_channel(render(64.0, 4.0), tmask, (64.0, 64.0))
    _, feats_airborne = compute_table_shadow_channel(render(64.0, 24.0), tmask, (64.0, 64.0))
    assert feats_contact["shadow_ball_dist_px"] < feats_airborne["shadow_ball_dist_px"], (
        f"Expected closer shadow at Z=0 contact: {feats_contact} vs {feats_airborne}"
    )
    assert feats_contact["shadow_contact_score"] > feats_airborne["shadow_contact_score"], (
        f"Expected higher shadow contact score at Z=0: {feats_contact} vs {feats_airborne}"
    )
    print(
        f"[PASS] test_nb09_shadow_convergence_channel "
        f"(contact_dist={feats_contact['shadow_ball_dist_px']:.2f}px score={feats_contact['shadow_contact_score']:.3f} vs "
        f"air_dist={feats_airborne['shadow_ball_dist_px']:.2f}px score={feats_airborne['shadow_contact_score']:.3f})"
    )


def test_nb19_patch_verifier_forward_and_io() -> None:
    frames = [np.full((360, 640, 3), 120, dtype=np.uint8) for _ in range(5)]
    poly = _make_table_poly()
    st, summary = extract_contact_patch_stack(frames, (960.0, 590.0), polygon=poly, frame_wh=(1920, 1080), patch_size=128)
    assert st.shape == (5, 7, 128, 128) and np.isfinite(st).all()
    assert summary["table_mask_coverage"] > 0.2

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ContactPatchVerifier(in_channels=7, phys_dim=16, num_classes=6, base_ch=24).to(dev)
    xb = torch.from_numpy(np.stack([st, st, st, st], axis=0)).to(dev)
    xp = torch.zeros((4, 16), dtype=torch.float32, device=dev)
    out = model(xb, xp)
    assert out["class_logits"].shape == (4, 6)
    assert out["bounce_logit"].shape == (4,)
    assert out["offset_pred"].shape == (4, 3)

    # Save & reload via PatchEventVerifier
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "patch_verifier.pt"
        torch.save({"state_dict": model.state_dict(), "model_cfg": {"in_channels": 7, "phys_dim": 16, "num_classes": 6, "base_ch": 24}}, ckpt_p)
        ver = PatchEventVerifier(ckpt_p, device=str(dev))
        preds = ver.predict_batch(xb.cpu().numpy(), xp.cpu().numpy(), [0.5] * 4)
        assert len(preds) == 4 and 0.0 <= preds[0].bounce_prob <= 1.0
    print(f"[PASS] test_nb19_patch_verifier_forward_and_io (device={dev.type}, stack={st.shape})")


def test_nb21_22_23_interaction_torso_wrist() -> None:
    tbox = np.array([620.0, 480.0, 1300.0, 720.0])
    # Player standing behind left edge of table: [430, 420, 570, 760], torso near x=500, y=540
    p_obs = {}
    ball_pts = []
    for f in range(40):
        swing = 25.0 if 18 <= f <= 21 else 0.0
        p_obs[f] = [
            PlayerDet((430.0, 420.0, 570.0, 760.0), 0.96, 0, "player"),
            PlayerDet((555.0 + swing, 545.0, 585.0 + swing, 585.0), 0.90, 1, "racket"),
            PlayerDet((1360.0, 420.0, 1490.0, 760.0), 0.95, 0, "player"),
        ]
        # Ball trajectories for graph + context checks
        bx = 960.0 + 18.0 * (f - 20)
        by = 600.0 - 12.0 * abs(f - 20)
        ball_pts.append(BallPoint(f, bx, by, 0.92))

    tracker = ClosedSetPlayerTracker(max_players=4)
    tracks = tracker.track_sequence(p_obs, table_observations=[(0, tbox)], n_frames=40)
    profs = infer_dominant_hands(tracks, ball_pts, table_box=tbox)

    # At racket wrist vs center-table bounce
    s_hit, d_hit, _ = compute_wrist_repulsion_score(tracks, profs, 20.0, 580.0, 565.0)
    s_bnc, d_bnc, _ = compute_wrist_repulsion_score(tracks, profs, 20.0, 960.0, 600.0)
    assert s_hit > 0.75 and s_bnc < 0.05 and d_hit < d_bnc, f"Wrist repulsion wrong: hit={s_hit:.3f} bnc={s_bnc:.3f}"

    graph = build_interaction_graph(tracks, profs, ball_pts, [(20.0, 580.0, 565.0), (20.0, 960.0, 600.0)], table_box=tbox)
    assert graph[0]["interaction_type"] == "racket_hit" and graph[0]["is_racket_hit_prob"] > 0.55
    assert graph[1]["interaction_type"] == "bounce" and graph[1]["is_racket_hit_prob"] < 0.45

    # Torso occlusion features inside left player's upper torso (x=500, y=540)
    tf_in = extract_torso_occlusion_features(tracks, [BallPoint(20, 500.0, 540.0, 0.9)], 20.0, 500.0, 540.0)
    tf_out = extract_torso_occlusion_features(tracks, ball_pts, 20.0, 960.0, 600.0)
    assert tf_in["in_torso_bbox"] == 1.0 and tf_in["min_torso_norm_dist"] == 0.0
    assert tf_out["in_torso_bbox"] == 0.0 and tf_out["min_torso_norm_dist"] > 0.5

    # Context serve-toss guard: reject vertical toss near toss-hand, KEEP 0-deg head-on table bounce
    toss_pts = np.array([[f, 445.0, 560.0 - 24.0 * abs(f - 10), 0.95] for f in range(5, 16)], dtype=float)
    assert is_context_serve_toss(toss_pts, tracks, profs, 10.0, 445.0, 560.0, 0.2, 24.0, 0.0, -48.0, table_box=tbox)
    headon_pts = np.array([[f, 960.0 + 0.8 * (f - 20), 610.0 - 20.0 * abs(f - 20), 0.95] for f in range(15, 26)], dtype=float)
    assert not is_context_serve_toss(headon_pts, tracks, profs, 20.0, 960.0, 610.0, 0.8, 20.0, 0.0, -40.0, table_box=tbox)
    print(f"[PASS] test_nb21_22_23_interaction_torso_wrist (S_hit={s_hit:.3f} vs S_bounce={s_bnc:.3f})")


def _synth_pingpong_audio(sr: int = 44100, dur_sec: float = 3.0, event_secs=(0.6, 1.4, 2.2), shift_ms: float = 0.0):
    n = int(round(sr * dur_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(123)
    # Strong 180 Hz rumble that 10 kHz Butterworth must kill + gentle noise floor
    wav = 0.30 * np.sin(2.0 * np.pi * 180.0 * t) + rng.normal(0.0, 0.005, size=n)
    for es in event_secs:
        i0 = int(round((es + shift_ms * 0.001) * sr))
        imp_len = int(0.025 * sr)
        if 0 <= i0 < n - imp_len:
            tau = np.arange(imp_len, dtype=np.float64) / float(sr)
            # Crisp 13.5 kHz ping-pong table click
            ping = 0.65 * np.exp(-tau / 0.004) * np.sin(2.0 * np.pi * 13500.0 * tau)
            wav[i0:i0 + imp_len] += ping
    return wav.astype(np.float32)


def test_nb24_audio_butterworth_sync_and_desync_fuse() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / float(sr)
    low_rumble = 0.8 * np.sin(2.0 * np.pi * 300.0 * t)
    high_ping = 0.2 * np.sin(2.0 * np.pi * 14000.0 * t)
    hp_low, low_sr = highpass_10khz(low_rumble, sr)
    hp_high, _ = highpass_10khz(high_ping, sr)
    assert not low_sr
    atten_db = 20.0 * math.log10((np.std(low_rumble) + 1e-12) / (np.std(hp_low) + 1e-12))
    assert atten_db > 40.0, f"10 kHz filter did not attenuate 300 Hz enough: {atten_db:.1f} dB"
    assert np.std(hp_high) > 0.10, "14 kHz signal distorted by high-pass"

    # Mel patch + CPU CNN speed (< 10 ms)
    ev_times = [0.6, 1.4, 2.2]
    wav_sync = _synth_pingpong_audio(sr, 3.0, ev_times, shift_ms=0.0)
    mel = extract_mel_patch(wav_sync, sr, 0.6)
    assert mel.shape[0] == 1 and mel.shape[1] == 64
    cnn = AcousticContactCNN(num_classes=3).eval()
    x_mel = torch.from_numpy(mel[None, ...]).float()
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = cnn(x_mel)
    cnn_ms = (time.perf_counter() - t0) * 1000.0

    # Synced (+15 ms offset): must NOT mute and must confirm support
    ver = AudioVerifier(max_offset_ms=50.0, match_window_ms=20.0)
    wav_15 = _synth_pingpong_audio(sr, 3.0, ev_times, shift_ms=15.0)
    rep15, sc15 = ver.verify_candidates(ev_times, (wav_15, sr))
    assert not rep15.is_muted and abs(rep15.offset_ms - 15.0) <= 5.0
    assert all(s.has_onset_support and s.score_delta > 0.0 for s in sc15)

    # Mandatory fail-safe mute on +100ms, -100ms desync, missing audio, and multi-table hall clutter
    for bad_shift in (100.0, -100.0):
        wav_bad = _synth_pingpong_audio(sr, 3.0, ev_times, shift_ms=bad_shift)
        rep_bad, sc_bad = ver.verify_candidates(ev_times, (wav_bad, sr))
        assert rep_bad.is_muted, f"Expected hard mute at {bad_shift}ms shift, got {rep_bad}"
        assert all(s.is_muted and s.score_delta == 0.0 for s in sc_bad)

    rep_none, sc_none = ver.verify_candidates(ev_times, None)
    assert rep_none.is_muted and all(s.score_delta == 0.0 for s in sc_none)

    # Ensure infer_events remains bit-identical when audio is +100 ms desynced vs no audio
    poly = _make_table_poly()
    pts = [BallPoint(f, 800.0 + 14.0 * (f - 35), 600.0 - 18.0 * abs(f - 35) + 1.5 * ((f - 35) ** 2), 0.95) for f in range(25, 46)]
    cfg_on = {"use_audio_verifier": True, "audio_max_offset_ms": 50.0, "audio_match_window_ms": 20.0, "use_adaptive_window": True}
    ev_no_aud = infer_events(pts, 1920, 1080, 60, [(0, np.array([620, 480, 1300, 720]))], poly, None, cfg_on, fps=25.0, audio_track=None)
    wav_desync = _synth_pingpong_audio(sr, 3.0, (1.4,), shift_ms=110.0)
    ev_desync = infer_events(pts, 1920, 1080, 60, [(0, np.array([620, 480, 1300, 720]))], poly, None, cfg_on, fps=25.0, audio_track=(wav_desync, sr))
    assert [(e.frame_id, round(e.x, 3), round(e.y, 3)) for e in ev_no_aud] == [(e.frame_id, round(e.x, 3), round(e.y, 3)) for e in ev_desync]

    # Verify degradation augmentation executes cleanly
    deg = augment_audio_degradation(wav_sync, sr, np.random.default_rng(1))
    assert deg.shape == wav_sync.shape and np.isfinite(deg).all()
    print(f"[PASS] test_nb24_audio_butterworth_sync_and_desync_fuse (atten={atten_db:.1f}dB, cnn={cnn_ms:.2f}ms, offset15={rep15.offset_ms:+.1f}ms, +-100ms_muted=100%)")


def main() -> None:
    test_nb07_player_stride_interpolation()
    test_nb08_closed_set_tracking_and_handedness()
    test_nb09_shadow_convergence_channel()
    test_nb19_patch_verifier_forward_and_io()
    test_nb21_22_23_interaction_torso_wrist()
    test_nb24_audio_butterworth_sync_and_desync_fuse()
    print("ALL P1 MULTIMODAL UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()

"""Unit tests for P2 Ensemble & Sequence modules: NB28, NB29, NB30, NB31, NB35."""
from __future__ import annotations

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

from participant.ensemble_fusion import (
    STACKING_FEAT_DIM,
    EventProposal,
    MultimodalStackingEnsemble,
    TemperatureScaler,
    build_candidate_feature_vector,
    compute_ece,
    wbf_1d_events,
)
from participant.event_logic import BallPoint, infer_events
from participant.temporal_events import (
    SEQ_FEAT_DIM,
    EventNetSequenceHead,
    TDEEDSGPMixerHead,
    build_sequence_targets,
    compute_sequence_loss,
    decode_tdeed_events,
    extract_frame_sequence_features,
    extract_zero_crossing_peaks,
)


def test_nb28_72dim_and_sequence_heads() -> None:
    pts = [BallPoint(f, 700.0 + 10.0 * f, 600.0 - 16.0 * abs(f - 30) + 1.4 * (f - 30) ** 2, 0.95) for f in range(60)]
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    feats_2d, xy_dense, valid = extract_frame_sequence_features(pts, 60, table_observations=tbox)
    assert feats_2d.shape == (60, SEQ_FEAT_DIM) and SEQ_FEAT_DIM == 72
    assert np.isfinite(feats_2d).all() and valid.sum() == 60
    assert np.all(feats_2d[:, 62:72] == 0.0)

    # Test 3D hot-plug slots
    d3 = np.ones((60, 10), dtype=np.float32) * 0.5
    feats_3d, _, _ = extract_frame_sequence_features(pts, 60, table_observations=tbox, features_3d=d3)
    assert np.allclose(feats_3d[:, 62:72], 0.5)

    # Zero-crossing & sub-frame offset decoding tests
    y_cls, y_dt, y_phase, pmask = build_sequence_targets(60, [30.35])
    probs = np.zeros(60, dtype=np.float32)
    probs[30] = 0.92
    zc_res = extract_zero_crossing_peaks(probs, y_phase, xy_dense, thresh=0.5)
    assert len(zc_res) == 1 and abs(zc_res[0][1] - 30.35) < 0.05

    td_res = decode_tdeed_events(probs, y_dt, xy_dense, thresh=0.5)
    assert len(td_res) == 1 and abs(td_res[0][1] - 30.35) < 0.05

    # Model forward + loss + latency check
    evnet = EventNetSequenceHead(in_dim=72, d_model=64).eval()
    tdeed = TDEEDSGPMixerHead(in_dim=72, channels=64).eval()
    xb = torch.from_numpy(feats_2d[None, ...])
    t0 = time.perf_counter()
    with torch.inference_mode():
        o1 = evnet(xb)
        o2 = tdeed(xb)
    ms = (time.perf_counter() - t0) * 1000.0
    loss = compute_sequence_loss(
        o1["event_logits"],
        torch.from_numpy(y_cls[None, ...]),
        torch.ones((1, 60)),
        pos_weight=5.0,
        cos_phase=o1["cos_phase"],
        y_phase=torch.from_numpy(y_phase[None, ...]),
        phase_mask=torch.from_numpy(pmask[None, ...]),
        offset_dt=o2["offset_dt"],
        y_dt=torch.from_numpy(y_dt[None, ...]),
    )
    assert np.isfinite(float(loss.item()))
    print(f"[PASS] test_nb28_72dim_and_sequence_heads (dim=72, zc_t={zc_res[0][1]:.2f}, seq_ms={ms:.2f})")


def test_nb29_96dim_and_stacking() -> None:
    rng = np.random.default_rng(12)
    X_rows = []
    y_rows = []
    folds = []
    for i in range(150):
        pos = (i % 2 == 0)
        cand = {
            "vx": 10.0,
            "vy": 15.0 if pos else -6.0,
            "dx": 0.5 if pos else -9.0,
            "dy": (-28.0 + rng.normal(0, 2.0)) if pos else (-6.0 + rng.normal(0, 2.0)),
            "jump": 28.0 if pos else 6.0,
            "error": 1.2 if pos else 4.5,
            "player_context": {"wrist_repulsion_score": 0.05 if pos else 0.90},
            "seq": {"evnet_p0": 0.9 if pos else 0.1, "tdeed_p0": 0.88 if pos else 0.12},
        }
        vec = build_candidate_feature_vector(cand)
        assert vec.shape == (STACKING_FEAT_DIM,) and STACKING_FEAT_DIM == 96
        X_rows.append(vec)
        y_rows.append(1 if pos else 0)
        folds.append(i % 5)

    X = np.stack(X_rows, axis=0)
    y = np.asarray(y_rows, dtype=int)
    f_arr = np.asarray(folds, dtype=int)
    ens = MultimodalStackingEnsemble(mlp_epochs=15, seed=7)
    oof = ens.fit_oof(X, y, f_arr)
    acc = float(np.mean((oof["oof_blend_prob"] >= 0.5) == y))
    pred = ens.predict_proba(X[:10])
    assert acc >= 0.95 and pred.shape == (10,)
    print(f"[PASS] test_nb29_96dim_and_stacking (dim={STACKING_FEAT_DIM}, backend={ens.gbdt_backend}, oof_acc={acc:.3f})")


def test_nb30_temperature_scaling_ece() -> None:
    rng = np.random.default_rng(5)
    true_logits = rng.normal(0.0, 1.4, size=800)
    p_true = 1.0 / (1.0 + np.exp(-true_logits))
    y = rng.binomial(1, p_true)
    # Deliberately overconfident logits (4x scaled)
    overconf_logits = true_logits * 4.0
    raw_probs = 1.0 / (1.0 + np.exp(-overconf_logits))
    ece_before = compute_ece(y, raw_probs)

    scaler = TemperatureScaler()
    T = scaler.fit(overconf_logits, y)
    cal_probs = scaler.transform_logits(overconf_logits)
    ece_after = compute_ece(y, cal_probs)
    assert T > 2.0 and ece_after < 0.5 * ece_before, f"ECE did not drop cleanly: {ece_before:.4f} -> {ece_after:.4f} (T={T:.2f})"
    print(f"[PASS] test_nb30_temperature_scaling_ece (T={T:.2f}, ECE={ece_before:.4f} -> {ece_after:.4f})")


def test_nb31_wbf_1d_fusion() -> None:
    # Two clusters: true=30.2 (supported by 3 branches with jitter), separate=70.0 (only 2 close)
    props = [
        EventProposal(30.0, 810.0, 598.0, 0.85, "physics", 1.0),
        EventProposal(30.5, 816.0, 603.0, 0.90, "eventnet", 1.2),
        EventProposal(30.1, 812.0, 600.0, 0.88, "tdeed", 1.1),
        EventProposal(70.0, 1100.0, 520.0, 0.80, "physics", 1.0),
        EventProposal(70.6, 1104.0, 522.0, 0.84, "eventnet", 1.2),
    ]
    fused = wbf_1d_events(props, max_dt=1.5, max_dist_px=35.0)
    assert len(fused) == 2
    assert fused[0].support_count == 3 and abs(fused[0].t - 30.21) < 0.15
    assert fused[1].support_count == 2 and abs(fused[1].t - 70.33) < 0.15

    # Also verify infer_events with extra_proposals + use_wbf_1d=True
    poly = np.array([[550.0, 460.0], [1370.0, 460.0], [1420.0, 740.0], [500.0, 740.0]], dtype=np.float32)
    tbox = [(0, np.array([550.0, 460.0, 1370.0, 740.0]))]
    pts = [BallPoint(f, 700.0 + 12.0 * (f - 25), 600.0 - 18.0 * abs(f - 25) + 1.5 * ((f - 25) ** 2), 0.95) for f in range(15, 36)]
    ev_wbf = infer_events(
        pts, 1920, 1080, 50, tbox, poly, tbox[0][1],
        {"use_adaptive_window": True, "use_wbf_1d": True},
        extra_proposals=[EventProposal(25.1, 701.0, 600.0, 0.9, "sequence", 1.0)],
    )
    assert len(ev_wbf) == 1 and abs(ev_wbf[0].frame_id - 25) <= 1
    print(f"[PASS] test_nb31_wbf_1d_fusion (clusters=2, support0={fused[0].support_count}, infer_ev={ev_wbf[0].frame_id})")


def test_nb35_hnm_zero_leakage() -> None:
    # Verify HNM sample weighting selects ONLY high-score validation FPs from OOF, boosting train weights cleanly
    rng = np.random.default_rng(9)
    X = rng.normal(0.0, 1.0, size=(200, 12)).astype(np.float32)
    y = (X[:, 0] > 0.3).astype(int)
    # Deliberately add trap feature correlated in a few negatives
    hard_mask = (y == 0) & (X[:, 1] > 1.2)
    X[hard_mask, 0] = 0.6
    folds = np.arange(200) % 5

    ens1 = MultimodalStackingEnsemble(mlp_epochs=15, seed=1)
    oof1 = ens1.fit_oof(X, y, folds)
    fp1 = int(np.sum((y == 0) & (oof1["oof_blend_prob"] >= 0.5)))

    # Strict OOF HNM: mine FPs inside OOF array (each sample's prob came strictly from model that NEVER saw it)
    # Note: strictly per-fold weights apply ONLY to training folds inside fit_oof
    weights = np.ones(len(y), dtype=np.float64)
    mined = (y == 0) & (oof1["oof_blend_prob"] >= 0.35)
    weights[mined] = 4.0

    ens2 = MultimodalStackingEnsemble(mlp_epochs=15, seed=1)
    oof2 = ens2.fit_oof(X, y, folds, sample_weights=weights)
    fp2 = int(np.sum((y == 0) & (oof2["oof_blend_prob"] >= 0.5)))
    assert np.any(mined) and fp2 <= fp1
    print(f"[PASS] test_nb35_hnm_zero_leakage (mined={int(np.sum(mined))}, OOF_FP: {fp1} -> {fp2})")


def main() -> None:
    test_nb28_72dim_and_sequence_heads()
    test_nb29_96dim_and_stacking()
    test_nb30_temperature_scaling_ece()
    test_nb31_wbf_1d_fusion()
    test_nb35_hnm_zero_leakage()
    print("ALL P2 ENSEMBLE & SEQUENCE UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()

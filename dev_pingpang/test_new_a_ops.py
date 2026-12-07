"""Unit tests for New-A Track 2D perception, calibration, and TRT runtime helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))

from participant.ball_detector import BallDetector, IN_H, IN_W, decode_heatmap_peaks  # noqa: E402
from participant.local_vision_ops import (  # noqa: E402
    Frame2DPerception,
    analyze_edge_and_net_kinematics,
    compute_local_optical_flow_reversal,
    decode_simcc_1d,
    detect_net_vibration,
    recover_weak_ball_responses,
)
from participant.table_detector import (  # noqa: E402
    DynamicTableTracker,
    TABLE_HALF_LEN_M,
    TABLE_HALF_WID_M,
    TableDetector,
    TableHomography,
    refine_corners_pnlcalib,
    select_main_table,
)
from participant.trt_runtime import RingRoiBuffer, default_trt_cache_dir  # noqa: E402


def test_na04_first_frame_replication_no_black_init():
    seen_inputs = []

    def fake_infer(inp):
        seen_inputs.append(inp.copy())
        out = np.zeros((1, 3, IN_H, IN_W), dtype=np.float32)
        out[0, :, 100, 200] = 0.95
        return out

    det = BallDetector(fake_infer, "dummy.onnx")
    f0 = np.full((720, 1280, 3), 128, dtype=np.uint8)
    pt = det.detect(f0, 1280, 720)
    assert pt is not None
    # All 3 temporal slots (channels 0..2, 3..5, 6..8) must be identical on frame 0
    inp0 = seen_inputs[0][0]
    assert np.allclose(inp0[0:3], inp0[3:6])
    assert np.allclose(inp0[3:6], inp0[6:9])


def test_na05_dark_coh_subpixel_and_top5_low_threshold():
    hm = np.zeros((IN_H, IN_W), dtype=np.float32)
    yy, xx = np.mgrid[0:IN_H, 0:IN_W]
    gt_x, gt_y = 256.35, 144.25
    hm += 0.90 * np.exp(-((xx - gt_x) ** 2 + (yy - gt_y) ** 2) / (2 * 1.5**2))
    # Add 4 secondary weak peaks above 0.20
    for i, (px, py, val) in enumerate([(50, 50, 0.25), (100, 80, 0.30), (400, 200, 0.22), (450, 220, 0.28)]):
        hm[py, px] = val

    peaks = decode_heatmap_peaks(hm, orig_w=IN_W, orig_h=IN_H, score_th=0.20, top_k=5)
    assert len(peaks) == 5
    assert abs(peaks[0].x - gt_x) < 0.1
    assert abs(peaks[0].y - gt_y) < 0.1
    assert peaks[0].area >= 1 and peaks[0].mass > 0


def test_na02_and_na24_tmp_cache_and_ring_roi_buffer():
    cache_dir = default_trt_cache_dir("fp16")
    assert "dgdd_trt_cache" in str(cache_dir)
    assert cache_dir.exists()

    buf = RingRoiBuffer(capacity=4, roi_size=192)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for fid in range(6):
        buf.push_crop(fid, frame, center_x_1080=10.0, center_y_1080=10.0)
    assert len(buf) == 4
    assert buf.get(0) is None and buf.get(1) is None
    crop5 = buf.get(5)
    assert crop5 is not None and crop5.shape == (192, 192, 3)


def test_na12_na15_na17_na18_table_geometry():
    # Edge-enhanced prepare
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    inp4 = TableDetector.prepare_with_edges(frame)
    assert inp4.shape == (1, 4, 192, 320)

    # Homography round-trip
    corners = np.array([[400, 400], [1520, 400], [1650, 820], [270, 820]], dtype=np.float32)
    hom = TableHomography(corners)
    cx, cy = hom.metric_to_img(0.0, 0.0)
    u, v = hom.img_to_metric(cx, cy)
    assert abs(u) < 1e-4 and abs(v) < 1e-4
    assert hom.is_inside_table(cx, cy)
    assert hom.signed_edge_distance(cx, cy) > 0.7

    # PnLCalib line refinement on synthetic white-border table
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    import cv2
    cv2.polylines(img, [pts], isClosed=True, color=(255, 255, 255), thickness=3)
    noisy = corners + np.array([[4.0, -3.0], [-3.0, 4.0], [3.0, 3.0], [-4.0, -2.0]], dtype=np.float32)
    refined = refine_corners_pnlcalib(img, noisy)
    assert np.mean(np.linalg.norm(refined - corners, axis=1)) < 3.0

    # DynamicTableTracker smoothing & shot-cut reset
    tracker = DynamicTableTracker(alpha=0.5, cut_thresh_px=50.0)
    b0 = np.array([400, 400, 1500, 800], dtype=np.float32)
    tracker.update(0, b0)
    b1 = tracker.update(5, b0 + 10.0)
    assert np.allclose(b1, b0 + 5.0)
    b_cut = tracker.update(10, b0 + 200.0)
    assert np.allclose(b_cut, b0 + 200.0)

    # Multi-table selection
    main = select_main_table(
        [np.array([50, 50, 300, 200]), np.array([400, 400, 1500, 800])],
        ball_points_1080=[(950, 500), (960, 520)],
    )
    assert main is not None and main[0] == 400


def test_na28_to_na32_local_vision_ops():
    # NA28 SimCC decode
    sx = np.zeros(384, dtype=np.float32)
    sy = np.zeros(384, dtype=np.float32)
    sx[192] = 10.0
    sy[192] = 10.0
    x1080, y1080, conf = decode_simcc_1d(sx, sy, roi_center_1080=(500.0, 600.0), roi_size=192, split_ratio=2.0)
    assert abs(x1080 - 500.0) < 0.1 and abs(y1080 - 600.0) < 0.1 and conf > 0.9

    # NA29 weak ball recovery
    hm = np.zeros((288, 512), dtype=np.float32)
    hm[100, 200] = 0.15
    rec = recover_weak_ball_responses(
        known_points=[(0, 720.0, 375.0), (1, 735.0, 375.0), (2, 750.0, 375.0)],
        heatmaps_by_fid={3: hm},
        target_fids=[3],
    )
    assert 3 in rec and rec[3].conf >= 0.12

    # NA30 net vibration
    r0 = np.zeros((32, 64, 3), dtype=np.uint8)
    r1 = np.full((32, 64, 3), 40, dtype=np.uint8)
    assert detect_net_vibration([r0, r1]) > 10.0

    # NA31 edge & net kinematics
    sig_in = analyze_edge_and_net_kinematics((10.0, 8.0), (9.0, -6.0), near_table_edge=True, near_net=False)
    assert sig_in["edge_label"] == "edge_in_top"
    sig_net = analyze_edge_and_net_kinematics((20.0, 0.0), (10.0, 0.0), near_table_edge=False, near_net=True)
    assert sig_net["is_net_touch"] is True

    # NA32 local optical flow reversal (smoke check on synthetic frames)
    p0 = np.zeros((96, 96, 3), dtype=np.uint8)
    p1 = np.zeros((96, 96, 3), dtype=np.uint8)
    p2 = np.zeros((96, 96, 3), dtype=np.uint8)
    p0[40:56, 40:56] = 255
    p1[40:56, 48:64] = 255
    p2[40:56, 40:56] = 255
    score = compute_local_optical_flow_reversal(p0, p1, p2)
    assert 0.0 <= score <= 1.0

    # Frozen contract dataclass smoke check
    perc = Frame2DPerception(frame_id=0)
    assert perc.frame_id == 0


def test_na06_and_na07_artifacts():
    cv_doc = json.loads((ROOT / "dev_pingpang" / "cv_folds_5.json").read_text(encoding="utf-8"))
    assert cv_doc["n_splits"] == 5
    assert cv_doc["n_train_videos"] == 154
    assert cv_doc["lockbox"]["n_videos"] == 15
    groups = [g for f in cv_doc["folds"] for g in f["source_groups"]]
    assert len(groups) == len(set(groups)) == 25

    prof = json.loads((ROOT / "dev_pingpang" / "data_distribution_profile.json").read_text(encoding="utf-8"))
    assert prof["dataset"]["train_videos"] == 154
    assert prof["scales"]["n_720p"] == 140
    assert prof["scales"]["n_1080p"] == 14


def test_na21_async_pipeline_and_na39_cuda_graph():
    import torch
    from participant.trt_runtime import AsyncPipelineRunner, CudaGraphRunner

    def batch_infer(x_bchw):
        return x_bchw.mean(axis=(2, 3), keepdims=False)

    def post_fn(fid, out_row):
        return float(out_row[0]) + fid

    pipe = AsyncPipelineRunner(batch_infer, post_fn, batch_size=4)
    pipe.start()
    for fid in range(10):
        pipe.submit(fid, np.full((1, 3, 8, 8), float(fid), dtype=np.float32))
    res = pipe.flush()
    pipe.close()
    assert len(res) == 10
    assert [f for f, _ in res] == list(range(10))
    assert all(abs(val - 2.0 * fid) < 1e-4 for fid, val in res)

    # NA39 CUDA Graph runner on GPU if available (CPU fallback otherwise)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sample = torch.randn(1, 3, 32, 32, device=device)
    runner = CudaGraphRunner(lambda t: t * 2.0 + 1.0, sample)
    out = runner(sample)
    assert torch.allclose(out, sample * 2.0 + 1.0, atol=1e-5)


def test_na36_flip_tta_na37_domain_adapter_na40_scheduler():
    from participant.table_detector import AdaptiveTableScheduler, OnlineTableDomainAdapter

    calls = {"n": 0}

    def low_conf_infer(inp):
        calls["n"] += 1
        out = np.zeros((1, 3, IN_H, IN_W), dtype=np.float32)
        # Put peak at x=100 for unflipped, mirrored for flipped
        if calls["n"] == 1:
            out[0, 1, 100, 100] = 0.30
        else:
            out[0, 1, 100, IN_W - 1 - 100] = 0.36
        return out

    det = BallDetector(low_conf_infer, "dummy.onnx")
    inp = det.build_input(np.zeros((720, 1280, 3), dtype=np.uint8))
    peaks, triggered = det.infer_with_optional_flip_tta(inp)
    assert triggered is True and calls["n"] == 2
    assert len(peaks[1]) >= 1 and peaks[1][0].conf > 0.31

    # NA40 adaptive scheduler
    sched = AdaptiveTableScheduler(static_interval=10, dynamic_interval=2, motion_thresh_px=6.0)
    assert sched.current_interval == 10
    sched.observe(np.array([400, 400, 1500, 800]))
    sched.observe(np.array([420, 400, 1520, 800]))  # motion > 6px -> densify
    assert sched.current_interval == 2

    # NA37 online domain adapter
    adapter = OnlineTableDomainAdapter(max_init_frames=5)
    frames = [np.full((270, 480, 3), (30, 80, 160), dtype=np.uint8) for _ in range(5)]
    stats = adapter.fit(frames, np.array([400, 400, 1500, 800], dtype=np.float32))
    assert stats is not None
    mask = adapter.score_table_mask(frames[0])
    assert mask.shape == (270, 480) and float(mask.mean()) > 0.8


def test_na25_to_na27_na33_and_na08_compliance():
    import torch
    sys.path.insert(0, str(ROOT / "dev_pingpang"))
    from advanced_ball_models import (
        MedianBgTrackNetV3,
        compute_median_background,
        fuse_heterogeneous_heatmaps,
        synthesize_motion_blur_streak,
    )

    # NA25 synthetic blur streak
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    streaked = synthesize_motion_blur_streak(img, (160.0, 90.0), length_px=40.0, angle_rad=0.2)
    assert int(streaked.max()) > 100

    # NA27 median background & static vs shifted camera check
    static_frames = [np.full((90, 160, 3), 50, dtype=np.uint8) for _ in range(5)]
    med, ok = compute_median_background(static_frames)
    assert ok and med is not None and med.shape == (90, 160, 3)

    # NA25 + NA26 + NA27 forward pass
    net = MedianBgTrackNetV3(in_ch=18, base_c=16, out_frames=5)
    x = torch.randn(1, 18, 64, 128)
    heat, blur_vec = net(x)
    assert heat.shape == (1, 5, 64, 128) and blur_vec.shape == (1, 2, 64, 128)

    # NA33 heterogeneous heatmap fusion
    h1 = np.zeros((288, 512), dtype=np.float32)
    h2 = np.zeros((432, 768), dtype=np.float32)
    h1[144, 256] = 0.8
    h2[216, 384] = 0.9
    fused = fuse_heterogeneous_heatmaps([h1, h2], weights=[0.4, 0.6])
    assert fused.shape == (432, 768) and float(fused.max()) > 0.5

    # NA08 compliance whitelist document exists
    assert (ROOT / "dev_pingpang" / "COMPLIANCE_WHITELIST.md").is_file()


def test_na12_na28_na34_na35_na41_na42_end_to_end():
    import torch
    sys.path.insert(0, str(ROOT / "dev_pingpang"))
    from train_table_13pt_simcc import LightTable13PtSimCC, simcc_kl_loss
    from train_stage2_simcc import Stage2BallSimCC, stage2_simcc_loss
    from distill_ball_student import blend_teacher_probs, distill_heatmap_loss
    from ohem_hard_mining import OhemHeatmapLoss, apply_domain_drift_augmentation
    from multitask_shared_backbone import MultiTaskSharedVisionNet
    from eval_int8_safety import decide_int8_rollout, inspect_int8_eligibility
    from verify_fp16_precision import audit_fp16_precision

    # NA12 13-pt table SimCC forward & loss
    m13 = LightTable13PtSimCC()
    px, py = m13(torch.randn(2, 4, 192, 320))
    assert px.shape == (2, 13, 640) and py.shape == (2, 13, 384)
    loss13 = simcc_kl_loss(px, py, torch.rand(2, 13, 2))
    assert torch.isfinite(loss13)

    # NA28 Stage-2 192x192 SimCC forward & loss
    m_s2 = Stage2BallSimCC()
    sx, sy = m_s2(torch.randn(2, 3, 192, 192))
    assert sx.shape == (2, 384) and sy.shape == (2, 384)
    loss_s2 = stage2_simcc_loss(sx, sy, torch.full((2, 2), 96.0))
    assert torch.isfinite(loss_s2)

    # NA34 Multi-teacher distillation
    t1 = torch.rand(1, 3, 36, 64)
    t2 = torch.rand(1, 3, 72, 128)
    blended = blend_teacher_probs([t1, t2], weights=[0.4, 0.6])
    assert blended.shape == (1, 3, 72, 128)
    d_loss = distill_heatmap_loss(torch.randn(1, 3, 72, 128), blended, torch.zeros(1, 3, 72, 128))
    assert torch.isfinite(d_loss)

    # NA35 OHEM + adversarial domain drift
    ohem = OhemHeatmapLoss()
    ol = ohem(torch.randn(1, 3, 32, 32), torch.zeros(1, 3, 32, 32))
    assert torch.isfinite(ol)
    aug = apply_domain_drift_augmentation(np.full((64, 64, 3), 200, dtype=np.uint8), mode="orange_shift", seed=1)
    assert aug.shape == (64, 64, 3)

    # NA41 Multi-task shared backbone
    mt = MultiTaskSharedVisionNet(in_ch=9, base_c=16, in_h=144, in_w=256)
    mt_out = mt(torch.randn(1, 9, 144, 256))
    assert mt_out["ball_heat"].shape == (1, 3, 144, 256)
    assert mt_out["blur_vec"].shape == (1, 2, 144, 256)
    assert mt_out["table_simcc_x"].shape == (1, 13, 256)

    # NA42 INT8 safety gate + NA23 FP16 audit on table.onnx
    table_onnx = ROOT / "participant" / "pingpang" / "participant" / "weights" / "table.onnx"
    elig = inspect_int8_eligibility(table_onnx)
    assert "int8_eligible" in elig
    assert decide_int8_rollout(0.9500, 0.9495)["approved"] is True
    assert decide_int8_rollout(0.9500, 0.9450)["approved"] is False

    fp16_rep = audit_fp16_precision(table_onnx, (1, 3, 192, 320))
    assert fp16_rep["rel_max_diff"] < 5e-3 and fp16_rep["peak_shift_px"] < 0.5

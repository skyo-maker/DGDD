"""Local 1080p fine-grained vision operators and frozen Frame2DPerception contract.

Covers:
- Cross-line frozen contract: Frame2DPerception (Track A -> Track B & 3D Track).
- NA28: Stage-2 1080p 192x192 local ROI Zoom SimCC refinement decoder.
- NA29: Weak-response parabolic extrapolation & low-threshold (0.12) heatmap recovery.
- NA30: Net vibration high-frequency frame-diff detector.
- NA31: Edge-IN vs Edge-OUT 4x velocity kink & net speed-drop perturbation detector.
- NA32: Local 96x96 dense optical flow reversal detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .ball_detector import BallPeak


@dataclass
class Frame2DPerception:
    """Frozen cross-track perception output per frame (1920x1080 canonical plane)."""

    frame_id: int
    ball_peaks: list[BallPeak] = field(default_factory=list)
    table_keypoints_13: np.ndarray | None = None  # shape (13, 2) in 1080p
    homography_metric_to_img: np.ndarray | None = None  # shape (3, 3)
    homography_img_to_metric: np.ndarray | None = None  # shape (3, 3)
    roi_192: np.ndarray | None = None  # 192x192 uint8 crop around primary ball
    net_vibration_score: float = 0.0
    edge_4x_signal: dict[str, Any] = field(default_factory=dict)
    local_flow_reversal_score: float = 0.0


def decode_simcc_1d(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    roi_center_1080: tuple[float, float],
    roi_size: int = 192,
    split_ratio: float = 2.0,
) -> tuple[float, float, float]:
    """NA28: Decode 1D SimCC logits/probs for a 192x192 local ROI into 1080p coords."""
    px = np.asarray(simcc_x, dtype=np.float64).ravel()
    py = np.asarray(simcc_y, dtype=np.float64).ravel()
    # Softmax if not already normalized probabilities
    if px.min() < 0 or abs(px.sum() - 1.0) > 1e-2:
        ex = np.exp(px - px.max())
        px = ex / ex.sum()
    if py.min() < 0 or abs(py.sum() - 1.0) > 1e-2:
        ey = np.exp(py - py.max())
        py = ey / ey.sum()

    ix = int(np.argmax(px))
    iy = int(np.argmax(py))
    # Local 5-bin expected value around argmax for subpixel precision
    lx0, lx1 = max(0, ix - 2), min(len(px), ix + 3)
    ly0, ly1 = max(0, iy - 2), min(len(py), iy + 3)
    sub_x = px[lx0:lx1]
    sub_y = py[ly0:ly1]
    rx = float((np.arange(lx0, lx1) * sub_x).sum() / max(1e-12, sub_x.sum())) / split_ratio
    ry = float((np.arange(ly0, ly1) * sub_y).sum() / max(1e-12, sub_y.sum())) / split_ratio

    half = roi_size / 2.0
    x_1080 = float(roi_center_1080[0] - half + rx)
    y_1080 = float(roi_center_1080[1] - half + ry)
    conf = float(min(px[ix], py[iy]))
    return x_1080, y_1080, conf


def recover_weak_ball_responses(
    known_points: list[tuple[int, float, float]],
    heatmaps_by_fid: dict[int, np.ndarray],
    target_fids: list[int],
    search_radius_1080: float = 35.0,
    weak_th: float = 0.12,
) -> dict[int, BallPeak]:
    """NA29: Fit local parabola over known arc points and recover weak heatmap peaks."""
    if len(known_points) < 3 or not target_fids:
        return {}

    pts = sorted(known_points, key=lambda p: p[0])
    ts = np.array([p[0] for p in pts], dtype=np.float64)
    xs = np.array([p[1] for p in pts], dtype=np.float64)
    ys = np.array([p[2] for p in pts], dtype=np.float64)

    deg = 2 if len(pts) >= 4 else 1
    poly_x = np.poly1d(np.polyfit(ts, xs, deg=deg))
    poly_y = np.poly1d(np.polyfit(ts, ys, deg=deg))

    recovered: dict[int, BallPeak] = {}
    for fid in target_fids:
        hm = heatmaps_by_fid.get(fid)
        if hm is None:
            continue
        h, w = hm.shape
        pred_x = float(poly_x(fid))
        pred_y = float(poly_y(fid))
        if not (0 <= pred_x < 1920 and 0 <= pred_y < 1080):
            continue

        hx = pred_x * w / 1920.0
        hy = pred_y * h / 1080.0
        rx = max(2, int(np.ceil(search_radius_1080 * w / 1920.0)))
        ry = max(2, int(np.ceil(search_radius_1080 * h / 1080.0)))

        x0, x1 = max(0, int(hx) - rx), min(w, int(hx) + rx + 1)
        y0, y1 = max(0, int(hy) - ry), min(h, int(hy) + ry + 1)
        patch = hm[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        max_val = float(patch.max())
        if max_val < weak_th:
            continue

        ly, lx = np.unravel_index(int(np.argmax(patch)), patch.shape)
        px, py = x0 + int(lx), y0 + int(ly)
        recovered[fid] = BallPeak(
            x=float(px * 1920.0 / w),
            y=float(py * 1080.0 / h),
            conf=max_val,
            mass=max_val,
            area=1,
            major_axis=1.0,
            minor_axis=1.0,
            angle_rad=0.0,
        )
    return recovered


def detect_net_vibration(
    net_rois_seq: list[np.ndarray],
    high_freq_th: float = 8.0,
) -> float:
    """NA30: Measure high-frequency oscillation energy along the white net tape ROI."""
    if len(net_rois_seq) < 2:
        return 0.0
    grays = [
        cv2.cvtColor(r, cv2.COLOR_RGB2GRAY).astype(np.float32) if r.ndim == 3 else r.astype(np.float32)
        for r in net_rois_seq
    ]
    energies = []
    for a, b in zip(grays, grays[1:]):
        diff = np.abs(b - a)
        # Focus on high-contrast edge/oscillation spikes
        spike = np.maximum(diff - high_freq_th, 0.0)
        energies.append(float(np.mean(spike)))
    return float(max(energies)) if energies else 0.0


def analyze_edge_and_net_kinematics(
    pre_vel: tuple[float, float],
    post_vel: tuple[float, float],
    near_table_edge: bool = False,
    near_net: bool = False,
) -> dict[str, Any]:
    """NA31: Distinguish Edge-IN vs Edge-OUT and detect >20% net-crossing speed drop."""
    vx0, vy0 = pre_vel
    vx1, vy1 = post_vel
    speed0 = float(np.hypot(vx0, vy0))
    speed1 = float(np.hypot(vx1, vy1))
    speed_drop_ratio = (speed0 - speed1) / max(1e-6, speed0)

    is_net_touch = bool(near_net and speed_drop_ratio > 0.20)

    # Vertical velocity reversal (downward vy0 > 0 -> upward vy1 < 0) indicates top-surface Edge-IN.
    # Pure horizontal kick with downward continuation indicates side-edge Edge-OUT.
    edge_label = "none"
    if near_table_edge:
        if vy0 > 1.0 and vy1 < -0.5:
            edge_label = "edge_in_top"
        elif abs(vx1 - vx0) > abs(vy1 - vy0) and vy1 >= 0:
            edge_label = "edge_out_side"
        else:
            edge_label = "ambiguous_edge"

    return {
        "speed_pre": speed0,
        "speed_post": speed1,
        "speed_drop_ratio": float(speed_drop_ratio),
        "is_net_touch": is_net_touch,
        "edge_label": edge_label,
    }


def compute_local_optical_flow_reversal(
    patch_prev_rgb: np.ndarray,
    patch_curr_rgb: np.ndarray,
    patch_next_rgb: np.ndarray,
) -> float:
    """NA32: Compute dense optical flow reversal score inside a local 96x96 candidate window."""
    if patch_prev_rgb.shape[:2] != (96, 96):
        patch_prev_rgb = cv2.resize(patch_prev_rgb, (96, 96))
    if patch_curr_rgb.shape[:2] != (96, 96):
        patch_curr_rgb = cv2.resize(patch_curr_rgb, (96, 96))
    if patch_next_rgb.shape[:2] != (96, 96):
        patch_next_rgb = cv2.resize(patch_next_rgb, (96, 96))

    g0 = cv2.cvtColor(patch_prev_rgb, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(patch_curr_rgb, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(patch_next_rgb, cv2.COLOR_RGB2GRAY)

    flow_in = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0)
    flow_out = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 2, 11, 2, 5, 1.1, 0)

    # Compare center 32x32 (ball region) vs outer ring (arm/background motion)
    c_in = flow_in[32:64, 32:64].mean(axis=(0, 1))
    c_out = flow_out[32:64, 32:64].mean(axis=(0, 1))
    mag_in = float(np.linalg.norm(c_in))
    mag_out = float(np.linalg.norm(c_out))
    if mag_in < 0.5 or mag_out < 0.5:
        return 0.0
    cos_sim = float(np.dot(c_in, c_out) / (mag_in * mag_out))
    # Reversal score in [0, 1]: 1.0 means exact 180-deg reversal
    return float(np.clip((1.0 - cos_sim) * 0.5, 0.0, 1.0))

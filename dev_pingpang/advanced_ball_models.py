"""Advanced ball perception models & heterogeneous heatmap fusion (NA25, NA26, NA27, NA33).

- NA25: BlurBall velocity-vector regression head (l*cos(theta), l*sin(theta)) + synthetic blur streak aug.
- NA26: TrackNetV4 Motion Prompt Layer (learnable power-normalized frame-diff attention gate).
- NA27: TrackNetV3 5-frame + median background model with camera-motion auto-degradation.
- NA33: Multi-branch heterogeneous heatmap fusion (original ball.onnx + TrackNetV5 + BlurBall).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class MotionPromptLayer(nn.Module):
    """NA26: TrackNetV4 explicit frame-difference attention gate for low-contrast balls."""

    def __init__(self, feat_channels: int, diff_channels: int = 2):
        super().__init__()
        # Learnable power exponent & scale for highlighting weak contrast motion
        self.log_gamma = nn.Parameter(torch.zeros(1, diff_channels, 1, 1))
        self.attn = nn.Sequential(
            nn.Conv2d(diff_channels, max(8, feat_channels // 2), kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(max(8, feat_channels // 2)),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, feat_channels // 2), feat_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, feat: torch.Tensor, frame_diff: torch.Tensor) -> torch.Tensor:
        if frame_diff.shape[-2:] != feat.shape[-2:]:
            frame_diff = F.interpolate(frame_diff, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gamma = torch.clamp(torch.exp(self.log_gamma), 0.25, 2.0)
        prompt = torch.pow(torch.clamp(frame_diff.abs(), min=1e-5), gamma)
        gate = self.attn(prompt)
        return feat * (1.0 + gate)


class BlurBallHead(nn.Module):
    """NA25: Dual-head outputting ball heatmap + dense blur velocity vector (vx, vy) = (l*cos, l*sin)."""

    def __init__(self, in_channels: int, out_frames: int = 3):
        super().__init__()
        self.heat_head = nn.Conv2d(in_channels, out_frames, kernel_size=1)
        self.blur_vec_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // 2, 2, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heat_logits = self.heat_head(feat)
        blur_vec = self.blur_vec_head(feat)  # (B, 2, H, W): (l*cos(theta), l*sin(theta))
        return heat_logits, blur_vec


def synthesize_motion_blur_streak(
    frame_rgb: np.ndarray,
    center_xy: tuple[float, float],
    length_px: float,
    angle_rad: float,
    ball_radius: int = 5,
) -> np.ndarray:
    """NA25: Synthesize high-speed 30-100px ball motion blur streak along angle_rad."""
    out = frame_rgb.copy()
    h, w = out.shape[:2]
    cx, cy = center_xy
    steps = max(4, int(length_px / 2.0))
    dx = 0.5 * length_px * np.cos(angle_rad)
    dy = 0.5 * length_px * np.sin(angle_rad)
    overlay = out.astype(np.float32)
    alpha = min(0.85, 3.0 / steps)
    for t in np.linspace(-1.0, 1.0, steps):
        px = int(round(cx + t * dx))
        py = int(round(cy + t * dy))
        if 0 <= px < w and 0 <= py < h:
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.circle(mask, (px, py), ball_radius, 1.0, -1)
            overlay = overlay * (1.0 - alpha * mask[..., None]) + 245.0 * (alpha * mask[..., None])
    return np.clip(overlay, 0, 255).astype(np.uint8)


def compute_median_background(
    frames_rgb: list[np.ndarray],
    max_frames: int = 61,
    cam_shift_thresh_px: float = 4.0,
) -> tuple[np.ndarray | None, bool]:
    """NA27: Compute median background; auto-disable if camera translation exceeds threshold."""
    if len(frames_rgb) < 3:
        return None, False
    sample = frames_rgb[:max_frames]
    # Check global camera shift between first and middle frame via phaseCorrelate
    g0 = cv2.cvtColor(sample[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_mid = cv2.cvtColor(sample[len(sample) // 2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    if float(np.mean(np.abs(g0 - g_mid))) >= 1.0:
        (sx, sy), resp = cv2.phaseCorrelate(g0, g_mid)
        if resp > 0.1 and float(np.hypot(sx, sy)) > cam_shift_thresh_px:
            return None, False
    med = np.median(sample, axis=0).astype(np.uint8)
    return med, True


class MedianBgTrackNetV3(nn.Module):
    """NA27: 5-frame sliding window (15ch) + median background (3ch) = 18ch complementary ball net."""

    def __init__(self, in_ch: int = 18, base_c: int = 24, out_frames: int = 5):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c),
            nn.SiLU(inplace=True),
        )
        self.prompt = MotionPromptLayer(base_c, diff_channels=2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_c, base_c * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 2),
            nn.SiLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_c * 2, base_c * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 4),
            nn.SiLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_c * 6, base_c * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 2),
            nn.SiLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_c * 3, base_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c),
            nn.SiLU(inplace=True),
        )
        self.head = BlurBallHead(base_c, out_frames=out_frames)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Extract explicit gray diff between center frame (ch 6..8) and neighbors (ch 3..5, 9..11)
        f_prev = x[:, 3:6].mean(dim=1, keepdim=True)
        f_curr = x[:, 6:9].mean(dim=1, keepdim=True)
        f_next = x[:, 9:12].mean(dim=1, keepdim=True)
        diff2 = torch.cat([f_curr - f_prev, f_next - f_curr], dim=1)

        e1 = self.prompt(self.enc1(x), diff2)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head(d1)


def fuse_heterogeneous_heatmaps(
    heatmaps: list[np.ndarray],
    weights: list[float] | None = None,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """NA33: Fuse multi-resolution heatmaps from heterogeneous ball models into a unified plane."""
    if not heatmaps:
        raise ValueError("heatmaps must be non-empty")
    if weights is None:
        weights = [1.0] * len(heatmaps)
    assert len(weights) == len(heatmaps)

    if target_hw is None:
        # Default to highest-resolution heatmap among branches
        target_hw = max((hm.shape[:2] for hm in heatmaps), key=lambda s: s[0] * s[1])
    th, tw = target_hw

    total_w = float(sum(weights))
    fused = np.zeros((th, tw), dtype=np.float32)
    for hm, w in zip(heatmaps, weights):
        if hm.shape[:2] != (th, tw):
            hm_resized = cv2.resize(hm.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        else:
            hm_resized = hm.astype(np.float32)
        fused += (float(w) / max(1e-9, total_w)) * hm_resized
    return fused

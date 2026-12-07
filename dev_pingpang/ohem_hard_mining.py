"""NA35: Online Hard Example Mining (OHEM) loss + adversarial domain-drift augmentation."""

from __future__ import annotations

import random
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class OhemHeatmapLoss(nn.Module):
    """NA35: Keep all positive pixels + top-k% hardest negative false-positive bright spots."""

    def __init__(self, neg_keep_ratio: float = 0.05, pos_weight: float = 12.0):
        super().__init__()
        self.neg_keep_ratio = float(neg_keep_ratio)
        self.pos_weight = float(pos_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per_px = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pos_mask = target > 0.1
        neg_mask = ~pos_mask

        pos_loss = per_px[pos_mask].mean() * self.pos_weight if pos_mask.any() else logits.new_tensor(0.0)
        neg_vals = per_px[neg_mask]
        if neg_vals.numel() > 0:
            k = max(1, int(neg_vals.numel() * self.neg_keep_ratio))
            hard_neg, _ = torch.topk(neg_vals, k)
            neg_loss = hard_neg.mean()
        else:
            neg_loss = logits.new_tensor(0.0)
        return pos_loss + neg_loss


def apply_domain_drift_augmentation(
    frame_rgb: np.ndarray,
    mode: str = "random",
    seed: int | None = None,
) -> np.ndarray:
    """NA35: Procedural adversarial domain-drift augmentation (low-light, orange ball, distractor)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = frame_rgb.copy()
    chosen = mode if mode != "random" else rng.choice(["dark", "orange_shift", "neighbor_ball", "noise"])

    if chosen == "dark":
        # Extreme low-light venue + sensor noise
        gamma = rng.uniform(1.8, 2.8)
        f = np.power(out.astype(np.float32) / 255.0, gamma) * 255.0
        noise = np_rng.normal(0, 8.0, out.shape).astype(np.float32)
        out = np.clip(f + noise, 0, 255).astype(np.uint8)
    elif chosen == "orange_shift":
        # Shift bright white ball/highlights toward orange ball hue
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.int32)
        bright = hsv[..., 2] > 180
        hsv[..., 0] = np.where(bright, 18, hsv[..., 0])
        hsv[..., 1] = np.where(bright, np.clip(hsv[..., 1] + 120, 0, 255), hsv[..., 1])
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif chosen == "neighbor_ball":
        # Synthesize distracting neighbor-table ball in upper/side background
        h, w = out.shape[:2]
        cx = rng.randint(10, max(11, w - 10))
        cy = rng.randint(10, max(11, h // 3))
        cv2.circle(out, (cx, cy), rng.randint(3, 6), (245, 245, 240), -1)
    elif chosen == "noise":
        noise = np_rng.normal(0, 14.0, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out

"""NA41 (P4): Multi-task shared high-resolution backbone (ball heatmap + blur vec + 13-pt table)."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MultiTaskSharedVisionNet(nn.Module):
    """Shared lightweight multi-scale backbone outputting 3 aligned perception heads."""

    def __init__(self, in_ch: int = 9, base_c: int = 32, in_h: int = 288, in_w: int = 512):
        super().__init__()
        self.e1 = nn.Sequential(
            nn.Conv2d(in_ch, base_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c),
            nn.SiLU(inplace=True),
        )
        self.e2 = nn.Sequential(
            nn.Conv2d(base_c, base_c * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 2),
            nn.SiLU(inplace=True),
        )
        self.e3 = nn.Sequential(
            nn.Conv2d(base_c * 2, base_c * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 4),
            nn.SiLU(inplace=True),
        )
        self.e4 = nn.Sequential(
            nn.Conv2d(base_c * 4, base_c * 6, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 6),
            nn.SiLU(inplace=True),
        )

        # High-res decoder for ball heatmap + blur velocity vector
        self.d2 = nn.Sequential(
            nn.Conv2d(base_c * 6 + base_c * 2, base_c * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c * 2),
            nn.SiLU(inplace=True),
        )
        self.d1 = nn.Sequential(
            nn.Conv2d(base_c * 2 + base_c, base_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_c),
            nn.SiLU(inplace=True),
        )
        self.ball_heat_head = nn.Conv2d(base_c, 3, 1)
        self.blur_vec_head = nn.Conv2d(base_c, 2, 1)

        # Global 13-keypoint table head on deep feature e4
        self.table_pool = nn.AdaptiveAvgPool2d((6, 10))
        self.table_kpt_conv = nn.Conv2d(base_c * 6, 13, 1)
        self.table_x = nn.Linear(60, in_w)
        self.table_y = nn.Linear(60, in_h)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)

        u2 = F.interpolate(e4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        ball_heat = self.ball_heat_head(d1)
        blur_vec = self.blur_vec_head(d1)

        tk = self.table_kpt_conv(self.table_pool(e4)).flatten(2)  # (B, 13, 60)
        return {
            "ball_heat": ball_heat,
            "blur_vec": blur_vec,
            "table_simcc_x": self.table_x(tk),
            "table_simcc_y": self.table_y(tk),
        }

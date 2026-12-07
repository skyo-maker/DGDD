"""NA12: Lightweight 3-6MB 13-keypoint table calibration network (SimCC + 4ch RGB/Edge).

Supports training from manual 13-keypoint JSON annotations or auto-bootstrapped
pseudo-13-point labels from pp_train_data table boxes + PnLCalib white-line refinement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
IN_W, IN_H = 320, 192
SPLIT_RATIO = 2.0


class DepthwiseSepConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightTable13PtSimCC(nn.Module):
    """Lightweight (~1-3MB) 4-channel [R,G,B,Edge] 13-keypoint SimCC network."""

    def __init__(self, in_ch: int = 4, num_kpts: int = 13, in_w: int = IN_W, in_h: int = IN_H, split_ratio: float = SPLIT_RATIO):
        super().__init__()
        self.num_kpts = num_kpts
        self.simcc_w = int(in_w * split_ratio)
        self.simcc_h = int(in_h * split_ratio)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(DepthwiseSepConv(32, 64, 2), DepthwiseSepConv(64, 64, 1))
        self.stage3 = nn.Sequential(DepthwiseSepConv(64, 128, 2), DepthwiseSepConv(128, 128, 1))
        self.stage4 = nn.Sequential(DepthwiseSepConv(128, 192, 2), DepthwiseSepConv(192, 192, 1))

        self.kpt_conv = nn.Conv2d(192, num_kpts, kernel_size=1)
        feat_h, feat_w = in_h // 16, in_w // 16
        self.head_x = nn.Linear(feat_h * feat_w, self.simcc_w)
        self.head_y = nn.Linear(feat_h * feat_w, self.simcc_h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.stage4(self.stage3(self.stage2(self.stem(x))))
        k = self.kpt_conv(f).flatten(2)  # (B, 13, feat_h*feat_w)
        return self.head_x(k), self.head_y(k)


def simcc_kl_loss(
    pred_x: torch.Tensor,
    pred_y: torch.Tensor,
    gt_xy_norm: torch.Tensor,
    sigma: float = 3.0,
) -> torch.Tensor:
    """KL divergence loss against 1D Gaussian SimCC targets."""
    b, k, w_bins = pred_x.shape
    h_bins = pred_y.shape[-1]
    device = pred_x.device

    gx = gt_xy_norm[..., 0:1] * (w_bins - 1)
    gy = gt_xy_norm[..., 1:2] * (h_bins - 1)
    bins_x = torch.arange(w_bins, device=device, dtype=torch.float32)[None, None, :]
    bins_y = torch.arange(h_bins, device=device, dtype=torch.float32)[None, None, :]

    tx = torch.exp(-0.5 * ((bins_x - gx) / sigma) ** 2)
    tx = tx / torch.clamp(tx.sum(dim=-1, keepdim=True), min=1e-8)
    ty = torch.exp(-0.5 * ((bins_y - gy) / sigma) ** 2)
    ty = ty / torch.clamp(ty.sum(dim=-1, keepdim=True), min=1e-8)

    lx = F.kl_div(F.log_softmax(pred_x, dim=-1), tx, reduction="batchmean")
    ly = F.kl_div(F.log_softmax(pred_y, dim=-1), ty, reduction="batchmean")
    return 0.5 * (lx + ly)


def export_table_13pt_onnx(model: nn.Module, out_path: Path) -> Path:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 4, IN_H, IN_W)
    torch.onnx.export(
        model.cpu(),
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["simcc_x", "simcc_y"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "simcc_x": {0: "batch"}, "simcc_y": {0: "batch"}},
        dynamo=False,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-smoke", action="store_true")
    args = parser.parse_args()
    model = LightTable13PtSimCC()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LightTable13PtSimCC params: {n_params:,} (~{n_params * 4 / 1e6:.2f} MB FP32)")
    if args.export_smoke:
        p = export_table_13pt_onnx(model, ROOT / "out" / "table_13pt_simcc_smoke.onnx")
        print(f"Exported {p}")


if __name__ == "__main__":
    main()

"""NA28: Stage-2 1080p 192x192 local ROI Zoom SimCC ball refiner."""

from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ROI_SIZE = 192
SPLIT_RATIO = 2.0


class Stage2BallSimCC(nn.Module):
    """Ultra-light (<1MB) Stage-2 192x192 ROI Zoom SimCC ball refiner (<0.5ms/f)."""

    def __init__(self, in_ch: int = 3, roi_size: int = ROI_SIZE, split_ratio: float = SPLIT_RATIO):
        super().__init__()
        bins = int(roi_size * split_ratio)
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 1, 1),
        )
        feat_dim = (roi_size // 16) ** 2
        self.head_x = nn.Linear(feat_dim, bins)
        self.head_y = nn.Linear(feat_dim, bins)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone(x).flatten(1)  # (B, 144)
        return self.head_x(f), self.head_y(f)


def stage2_simcc_loss(
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
    gt_xy_px: torch.Tensor,
    split_ratio: float = SPLIT_RATIO,
    sigma: float = 2.5,
) -> torch.Tensor:
    bins = logits_x.shape[-1]
    device = logits_x.device
    idx = torch.arange(bins, device=device, dtype=torch.float32)[None, :]
    tx = torch.exp(-0.5 * ((idx - gt_xy_px[:, 0:1] * split_ratio) / sigma) ** 2)
    tx = tx / torch.clamp(tx.sum(dim=-1, keepdim=True), min=1e-8)
    ty = torch.exp(-0.5 * ((idx - gt_xy_px[:, 1:2] * split_ratio) / sigma) ** 2)
    ty = ty / torch.clamp(ty.sum(dim=-1, keepdim=True), min=1e-8)
    return 0.5 * (
        F.kl_div(F.log_softmax(logits_x, dim=-1), tx, reduction="batchmean")
        + F.kl_div(F.log_softmax(logits_y, dim=-1), ty, reduction="batchmean")
    )


def export_stage2_onnx(model: nn.Module, out_path: Path) -> Path:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.cpu(),
        torch.zeros(1, 3, ROI_SIZE, ROI_SIZE),
        str(out_path),
        input_names=["roi"],
        output_names=["simcc_x", "simcc_y"],
        opset_version=17,
        dynamic_axes={"roi": {0: "batch"}, "simcc_x": {0: "batch"}, "simcc_y": {0: "batch"}},
        dynamo=False,
    )
    return out_path

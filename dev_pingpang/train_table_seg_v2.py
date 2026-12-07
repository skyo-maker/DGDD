"""NA13 & NA16: Lightweight table segmentation with 5-Fold CV, HSV color shift & Cutout occlusion."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "pp_train_data"
CV_PATH = ROOT / "dev_pingpang" / "cv_folds_5.json"

IN_W, IN_H = 320, 192


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightTableSegNet(nn.Module):
    """4-channel [RGB + SobelEdge] lightweight table segmentation fallback."""

    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.e1 = ConvBlock(in_ch, 24)
        self.e2 = ConvBlock(24, 48)
        self.e3 = ConvBlock(48, 96)
        self.e4 = ConvBlock(96, 128)
        self.d3 = ConvBlock(128 + 96, 96)
        self.d2 = ConvBlock(96 + 48, 48)
        self.d1 = ConvBlock(48 + 24, 24)
        self.out = nn.Conv2d(24, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.e4(self.pool(c))
        z = self.d3(torch.cat([F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c], dim=1))
        z = self.d2(torch.cat([F.interpolate(z, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        z = self.d1(torch.cat([F.interpolate(z, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        return self.out(z)


def add_edge_channel(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(gx, gy) / 255.0, 0.0, 1.0)[..., None]
    x = np.concatenate([rgb.astype(np.float32) / 255.0, edge], axis=2)
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def extract_table_samples(video_ids: list[str], stride: int = 12) -> list[tuple[np.ndarray, np.ndarray, str]]:
    ann_map = {}
    for p in sorted((DATA_ROOT / "annotations").glob("*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        ann_map[doc["video_id"]] = doc

    samples = []
    for vid in video_ids:
        doc = ann_map[vid]
        w, h = float(doc["frame_width"]), float(doc["frame_height"])
        gt = {}
        for f in doc["frames"]:
            bb = [b for a in f["annotations"] if a["label"] == "table" for b in a["bbox_xyxy"]]
            if bb:
                b = bb[0]
                gt[int(f["frame_id"])] = np.array([b[0] / w, b[1] / h, b[2] / w, b[3] / h], dtype=np.float32)
        cap = cv2.VideoCapture(str(DATA_ROOT / doc["video_path"]))
        fid = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if fid % stride == 0 and fid in gt:
                rgb = cv2.cvtColor(cv2.resize(bgr, (IN_W, IN_H)), cv2.COLOR_BGR2RGB)
                samples.append((rgb, gt[fid], vid))
            fid += 1
        cap.release()
    return samples


class TableAugDataset(Dataset):
    """NA13: Full HSV hue rotation + 30%-60% Cutout player-occlusion simulation."""

    def __init__(self, samples: list[tuple[np.ndarray, np.ndarray, str]], train: bool = True):
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rgb, box, _ = self.samples[idx]
        im = rgb.copy()
        b = box.copy()

        if self.train:
            if random.random() < 0.5:
                im = im[:, ::-1].copy()
                b[0], b[2] = 1.0 - b[2], 1.0 - b[0]

            # NA13: Full-range HSV hue shift for unusual table colors (gray/black/green/purple/red)
            if random.random() < 0.7:
                hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int32)
                hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180
                hsv[..., 1] = np.clip((hsv[..., 1].astype(np.float32) * random.uniform(0.2, 1.4)), 0, 255).astype(np.int32)
                hsv[..., 2] = np.clip((hsv[..., 2].astype(np.float32) * random.uniform(0.6, 1.3)), 0, 255).astype(np.int32)
                im = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

            # NA13: 30%-60% table occlusion Cutout
            if random.random() < 0.6:
                tx1, ty1, tx2, ty2 = np.rint(b * [IN_W, IN_H, IN_W, IN_H]).astype(int)
                tw, th = max(8, tx2 - tx1), max(8, ty2 - ty1)
                cw = int(tw * random.uniform(0.30, 0.55))
                ch = int(th * random.uniform(0.45, 0.75))
                cx = random.randint(max(0, tx1), max(0, tx2 - cw))
                cy = random.randint(max(0, ty1), max(0, ty2 - ch))
                fill = np.random.randint(20, 200, (1, 1, 3), dtype=np.uint8)
                im[cy : min(IN_H, cy + ch), cx : min(IN_W, cx + cw)] = fill

        mask = np.zeros((IN_H, IN_W), dtype=np.float32)
        x1, y1, x2, y2 = np.rint(b * [IN_W, IN_H, IN_W, IN_H]).astype(int)
        mask[max(0, y1) : min(IN_H, y2), max(0, x1) : min(IN_W, x2)] = 1.0

        return torch.from_numpy(add_edge_channel(im)), torch.from_numpy(mask[None]), torch.from_numpy(b)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-videos", type=int, default=0)
    args = parser.parse_args()

    cv_doc = json.loads(CV_PATH.read_text(encoding="utf-8"))
    val_vids = [v for f in cv_doc["folds"] if f["fold"] == args.fold for v in f["video_ids"]]
    train_vids = [v for f in cv_doc["folds"] if f["fold"] != args.fold for v in f["video_ids"]]
    if args.max_videos > 0:
        train_vids = train_vids[: args.max_videos]
        val_vids = val_vids[: max(2, args.max_videos // 4)]

    tr_samples = extract_table_samples(train_vids)
    va_samples = extract_table_samples(val_vids)
    print(f"TableSeg Fold {args.fold}: train={len(tr_samples)} frames, val={len(va_samples)} frames")

    tr_loader = DataLoader(TableAugDataset(tr_samples, train=True), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TableAugDataset(va_samples, train=False), batch_size=args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LightTableSegNet(in_ch=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = ROOT / "out" / f"table_seg_fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    best_iou = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for x, y, _ in tr_loader:
            x, y = x.to(device), y.to(device)
            z = model(x)
            bce = F.binary_cross_entropy_with_logits(z, y)
            p = torch.sigmoid(z)
            dice = 1.0 - (2.0 * (p * y).sum((1, 2, 3)) + 1.0) / ((p + y).sum((1, 2, 3)) + 1.0)
            loss = bce + dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(x)
        sched.step()

        model.eval()
        ious = []
        with torch.no_grad():
            for x, y, _ in va_loader:
                pred = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
                inter = (pred * y).sum((1, 2, 3))
                union = ((pred + y) > 0).float().sum((1, 2, 3))
                ious.extend((inter / torch.clamp(union, min=1.0)).tolist())
        miou = float(np.mean(ious)) if ious else 0.0
        print(f"Epoch {ep:02d}/{args.epochs} | loss={tot_loss/max(1,len(tr_samples)):.4f} | val_mIoU={miou:.4f}", flush=True)
        if miou > best_iou:
            best_iou = miou
            torch.save(model.state_dict(), best_pt)

    model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    model.eval()
    onnx_path = out_dir / "table_seg.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 4, IN_H, IN_W, device=device),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print(f"Saved best mIoU={best_iou:.4f} -> {onnx_path}")


if __name__ == "__main__":
    main()

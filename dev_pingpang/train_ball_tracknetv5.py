"""NA10 & NA11: Polarity-decoupled TrackNetV5 + R-STR + TOTNet occlusion training.

Reads strict 5-fold GroupKFold split from dev_pingpang/cv_folds_5.json.
Supports 768x432 (or 512x288) resolution, positive/negative frame-difference
polarity channels, Dice + Weighted BCE loss, TOTNet mean-patch occlusion
augmentation, and ONNX (<= opset 17) export + F1@10px evaluation.
"""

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

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ConvBnAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PolarityTrackNetV5(nn.Module):
    """Lightweight polarity-decoupled TrackNetV5 with R-STR residual refinement."""

    def __init__(self, in_ch: int = 13, base_c: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(ConvBnAct(in_ch, base_c), ConvBnAct(base_c, base_c))
        self.enc2 = nn.Sequential(ConvBnAct(base_c, base_c * 2, s=2), ConvBnAct(base_c * 2, base_c * 2))
        self.enc3 = nn.Sequential(ConvBnAct(base_c * 2, base_c * 4, s=2), ConvBnAct(base_c * 4, base_c * 4))
        self.enc4 = nn.Sequential(ConvBnAct(base_c * 4, base_c * 6, s=2), ConvBnAct(base_c * 6, base_c * 6))

        self.dec3 = nn.Sequential(ConvBnAct(base_c * 10, base_c * 4), ConvBnAct(base_c * 4, base_c * 4))
        self.dec2 = nn.Sequential(ConvBnAct(base_c * 6, base_c * 2), ConvBnAct(base_c * 2, base_c * 2))
        self.dec1 = nn.Sequential(ConvBnAct(base_c * 3, base_c), ConvBnAct(base_c, base_c))

        # R-STR: 3-frame residual temporal refinement head
        self.head_coarse = nn.Conv2d(base_c, 3, 1)
        self.r_str = nn.Sequential(
            ConvBnAct(base_c + 3, base_c),
            nn.Conv2d(base_c, 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        coarse = self.head_coarse(d1)
        refined = coarse + self.r_str(torch.cat([d1, torch.sigmoid(coarse)], dim=1))
        return refined


def build_polarity_input(frames_rgb: list[np.ndarray], in_w: int, in_h: int) -> np.ndarray:
    """Build 13-channel input: 3x RGB (9ch) + 4 polarity frame-diff channels."""
    resized = [cv2.resize(f, (in_w, in_h), interpolation=cv2.INTER_LINEAR) for f in frames_rgb]
    grays = [cv2.cvtColor(r, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0 for r in resized]

    # Positive & negative polarity differences: (t vs t-1) and (t+1 vs t)
    d1_pos = np.maximum(grays[1] - grays[0], 0.0)
    d1_neg = np.maximum(grays[0] - grays[1], 0.0)
    d2_pos = np.maximum(grays[2] - grays[1], 0.0)
    d2_neg = np.maximum(grays[1] - grays[2], 0.0)

    norms = [((r.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1) for r in resized]
    pol = np.stack([d1_pos, d1_neg, d2_pos, d2_neg], axis=0)
    return np.ascontiguousarray(np.concatenate(norms + [pol], axis=0), dtype=np.float32)


def make_gaussian_heatmap(cx: float | None, cy: float | None, w: int, h: int, sigma: float = 2.5) -> np.ndarray:
    hm = np.zeros((h, w), dtype=np.float32)
    if cx is None or cy is None:
        return hm
    x0, x1 = max(0, int(cx - 3 * sigma)), min(w, int(cx + 3 * sigma) + 1)
    y0, y1 = max(0, int(cy - 3 * sigma)), min(h, int(cy + 3 * sigma) + 1)
    if x1 <= x0 or y1 <= y0:
        return hm
    ys, xs = np.mgrid[y0:y1, x0:x1]
    hm[y0:y1, x0:x1] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    return hm


def collect_samples(video_ids: list[str]) -> list[dict]:
    ann_map = {}
    for p in sorted((DATA_ROOT / "annotations").glob("*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        ann_map[doc["video_id"]] = doc

    samples = []
    for vid in video_ids:
        doc = ann_map[vid]
        w, h = int(doc["frame_width"]), int(doc["frame_height"])
        gt_centers: dict[int, tuple[float, float] | None] = {}
        for f in doc["frames"]:
            bb = [b for a in f["annotations"] if a["label"] == "ball" for b in a["bbox_xyxy"]]
            if len(bb) == 1:
                b = bb[0]
                gt_centers[int(f["frame_id"])] = ((b[0] + b[2]) / 2.0 / w, (b[1] + b[3]) / 2.0 / h)
            else:
                gt_centers[int(f["frame_id"])] = None

        vpath = str(DATA_ROOT / doc["video_path"])
        n_frames = int(doc["num_frames"])
        for fid in range(1, n_frames - 1):
            samples.append({
                "video_id": vid,
                "video_path": vpath,
                "fids": (fid - 1, fid, fid + 1),
                "centers": (gt_centers.get(fid - 1), gt_centers.get(fid), gt_centers.get(fid + 1)),
            })
    return samples


class CachedTripletDataset(Dataset):
    """Pre-decoded frame store per video for fast multi-epoch GPU training."""

    def __init__(
        self,
        samples: list[dict],
        frames_by_video: dict[str, list[np.ndarray]],
        in_w: int,
        in_h: int,
        train: bool = True,
    ):
        self.samples = samples
        self.frames_by_video = frames_by_video
        self.in_w = in_w
        self.in_h = in_h
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        vframes = self.frames_by_video[s["video_id"]]
        f0, f1, f2 = [
            cv2.imdecode(vframes[f], cv2.IMREAD_COLOR) if vframes[f].ndim == 1 else vframes[f].copy()
            for f in s["fids"]
        ]
        if vframes[0].ndim == 1:
            f0 = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)
            f1 = cv2.cvtColor(f1, cv2.COLOR_BGR2RGB)
            f2 = cv2.cvtColor(f2, cv2.COLOR_BGR2RGB)
        centers = list(s["centers"])

        if self.train:
            # Horizontal flip
            if random.random() < 0.5:
                f0, f1, f2 = f0[:, ::-1].copy(), f1[:, ::-1].copy(), f2[:, ::-1].copy()
                centers = [(1.0 - c[0], c[1]) if c is not None else None for c in centers]

            # Brightness / orange-white color jitter
            if random.random() < 0.6:
                gain = random.uniform(0.75, 1.25)
                bias = random.uniform(-18, 18)
                for fr in (f0, f1, f2):
                    fr[:] = np.clip(fr.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

            # NA11: TOTNet mean-patch occlusion on middle frame (25% prob)
            if centers[1] is not None and random.random() < 0.25:
                h, w = f1.shape[:2]
                cx = int(centers[1][0] * w)
                cy = int(centers[1][1] * h)
                rad = random.randint(10, 24)
                x0, x1 = max(0, cx - rad), min(w, cx + rad)
                y0, y1 = max(0, cy - rad), min(h, cy + rad)
                if x1 > x0 and y1 > y0:
                    f1[y0:y1, x0:x1] = f1[y0:y1, x0:x1].mean(axis=(0, 1), keepdims=True).astype(np.uint8)

        inp = build_polarity_input([f0, f1, f2], self.in_w, self.in_h)
        target = np.stack([
            make_gaussian_heatmap(
                c[0] * self.in_w if c else None,
                c[1] * self.in_h if c else None,
                self.in_w,
                self.in_h,
            )
            for c in centers
        ], axis=0)
        return torch.from_numpy(inp), torch.from_numpy(target)


def preload_videos(samples: list[dict], in_w: int, in_h: int) -> dict[str, list[np.ndarray]]:
    paths = {s["video_id"]: s["video_path"] for s in samples}
    store: dict[str, list[np.ndarray]] = {}
    for vid, vpath in paths.items():
        cap = cv2.VideoCapture(vpath)
        arr = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            arr.append(buf if ok_enc else cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        cap.release()
        store[vid] = arr
    return store


def dice_wbce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos_weight = torch.tensor([12.0], device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(2, 3))
    union = (prob + target).sum(dim=(2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
    return bce + dice.mean()


def evaluate_fold(model: nn.Module, loader: DataLoader, device: str, in_w: int, in_h: int) -> dict[str, float]:
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            prob = torch.sigmoid(model(x))[:, 1].cpu().numpy()
            gt = y[:, 1].numpy()
            for bi in range(len(prob)):
                hm = prob[bi]
                g = gt[bi]
                has_gt = g.max() > 0.5
                pred_ok = hm.max() > 0.35
                if has_gt:
                    gy, gx = np.unravel_index(int(np.argmax(g)), g.shape)
                    if pred_ok:
                        py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
                        dist_1080 = np.hypot((px - gx) * 1920.0 / in_w, (py - gy) * 1080.0 / in_h)
                        if dist_1080 <= 10.0:
                            tp += 1
                        else:
                            fp += 1
                            fn += 1
                    else:
                        fn += 1
                elif pred_ok:
                    fp += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1_10px": round(f1, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=432)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-videos", type=int, default=0, help="Optional cap for quick smoke runs")
    args = parser.parse_args()

    cv_doc = json.loads(CV_PATH.read_text(encoding="utf-8"))
    val_vids = [v for f in cv_doc["folds"] if f["fold"] == args.fold for v in f["video_ids"]]
    train_vids = [v for f in cv_doc["folds"] if f["fold"] != args.fold for v in f["video_ids"]]
    if args.max_videos > 0:
        train_vids = train_vids[: args.max_videos]
        val_vids = val_vids[: max(2, args.max_videos // 4)]

    tr_samples = collect_samples(train_vids)
    va_samples = collect_samples(val_vids)
    print(f"Fold {args.fold}: train={len(tr_samples)} triplets ({len(train_vids)} videos), val={len(va_samples)} triplets ({len(val_vids)} videos)")

    frames_store = preload_videos(tr_samples + va_samples, args.width, args.height)
    tr_ds = CachedTripletDataset(tr_samples, frames_store, args.width, args.height, train=True)
    va_ds = CachedTripletDataset(va_samples, frames_store, args.width, args.height, train=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolarityTrackNetV5(in_ch=13, base_c=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_f1 = -1.0
    out_dir = ROOT / "out" / f"tracknetv5_fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(x)
                loss = dice_wbce_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * len(x)
        sched.step()

        metrics = evaluate_fold(model, va_loader, device, args.width, args.height)
        print(f"Epoch {ep:02d}/{args.epochs} | loss={tot_loss/max(1,len(tr_ds)):.4f} | val={metrics}", flush=True)
        if metrics["f1_10px"] > best_f1:
            best_f1 = metrics["f1_10px"]
            torch.save(model.state_dict(), best_pt)

    # Export ONNX <= opset 17
    model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    model.eval()
    dummy = torch.zeros(1, 13, args.height, args.width, device=device)
    onnx_path = out_dir / "tracknetv5.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    print(f"Saved best F1@10px={best_f1:.4f} -> {onnx_path}")


if __name__ == "__main__":
    main()

"""Train a small once-per-video table box regressor from training annotations.

The split is by original source group, never by adjacent frames.  Only the
resulting ONNX file is used in the competition package.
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
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
SIZE = (256, 144)
HELD_OUT = {"03", "11", "20", "24"}


class TableNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [3, 24, 48, 96, 128]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(widths[i], widths[i+1], 3, stride=2, padding=1),
                       nn.BatchNorm2d(widths[i+1]), nn.ReLU(inplace=True),
                       nn.Conv2d(widths[i+1], widths[i+1], 3, padding=1, groups=widths[i+1]),
                       nn.BatchNorm2d(widths[i+1]), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 5)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128*3*5, 128),
                                  nn.ReLU(inplace=True), nn.Linear(128, 4), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.features(x))


def extract(cache: Path) -> None:
    images, boxes, groups, video_ids, frame_ids = [], [], [], [], []
    for path in sorted((ROOT / "pp_train_data" / "annotations").glob("*/*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        gt = {}
        for f in doc["frames"]:
            bb = [b for a in f["annotations"] if a["label"] == "table"
                  for b in a["bbox_xyxy"]]
            if bb:
                gt[f["frame_id"]] = np.array(bb[0], np.float32) / np.array(
                    [doc["frame_width"], doc["frame_height"]]*2, np.float32)
        cap = cv2.VideoCapture(str(ROOT / "pp_train_data" / doc["video_path"]))
        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fid % 12 == 0 and fid in gt:
                images.append(cv2.cvtColor(cv2.resize(frame, SIZE), cv2.COLOR_BGR2RGB))
                boxes.append(gt[fid])
                groups.append(path.parent.name)
                video_ids.append(doc["video_id"])
                frame_ids.append(fid)
            fid += 1
        cap.release()
        assert fid == doc["num_frames"], (doc["video_id"], fid, doc["num_frames"])
    np.savez_compressed(cache, images=np.array(images, np.uint8),
                        boxes=np.array(boxes, np.float32), groups=np.array(groups),
                        video_ids=np.array(video_ids), frame_ids=np.array(frame_ids))
    print(f"extracted {len(images)} labelled frames into {cache}")


class TableData(Dataset):
    def __init__(self, images, boxes, train: bool):
        self.images = images
        self.boxes = boxes
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = self.images[i].astype(np.float32) / 255
        if self.train:
            image = np.clip(image * random.uniform(.7, 1.3)
                            + random.uniform(-.12, .12), 0, 1)
            if random.random() < .5:
                image = image[:, ::-1].copy()
                box = self.boxes[i].copy()
                box[0], box[2] = 1-box[2], 1-box[0]
            else:
                box = self.boxes[i]
        else:
            box = self.boxes[i]
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(box.copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cache = ROOT / "dev_pingpang" / "table_frames.npz"
    if not cache.exists():
        extract(cache)
    data = np.load(cache)
    mask = np.isin(data["groups"], list(HELD_OUT))
    train = TableData(data["images"][~mask], data["boxes"][~mask], True)
    val = TableData(data["images"][mask], data["boxes"][mask], False)
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TableNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = float("inf")
    history = []
    out = ROOT / "dev_pingpang" / "table_best.pt"
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = nn.functional.smooth_l1_loss(pred, y, beta=.03)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        scheduler.step()
        model.eval()
        abs_err = []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).cpu()
                abs_err.append((pred-y).abs().numpy())
        err = np.concatenate(abs_err)
        val_mean = float(err.mean())
        rec = {"epoch": epoch+1, "train_loss": round(total/len(train), 5),
               "val_mae_norm": round(val_mean, 5),
               "val_p90_box_error_1080p": round(float(np.quantile(
                   np.max(err * np.array([1920,1080,1920,1080]), axis=1), .9)), 1)}
        history.append(rec)
        if val_mean < best:
            best = val_mean
            torch.save(model.state_dict(), out)
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(rec, flush=True)
    report = {"seed": args.seed, "train_groups": sorted(set(data["groups"]) - HELD_OUT),
              "validation_groups": sorted(HELD_OUT), "train_samples": len(train),
              "validation_samples": len(val), "best_mae_norm": best,
              "history": history, "checkpoint": str(out)}
    (ROOT / "dev_pingpang" / "table_train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.export_onnx:
        model.load_state_dict(torch.load(out, map_location=device, weights_only=True))
        model.eval().cpu()
        onnx = ROOT / "dev_pingpang" / "table_experimental.onnx"
        torch.onnx.export(model, torch.zeros(1,3,SIZE[1],SIZE[0]), str(onnx),
                          input_names=["image"], output_names=["box"], opset_version=16)


if __name__ == "__main__":
    main()

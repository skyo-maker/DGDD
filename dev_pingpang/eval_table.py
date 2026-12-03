"""Diagnose held-out source groups of the experimental table regressor."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import torch

from train_table import ROOT, TableNet, HELD_OUT


data = np.load(ROOT / "dev_pingpang" / "table_frames.npz")
model = TableNet()
model.load_state_dict(torch.load(ROOT / "dev_pingpang" / "table_best.pt",
                                 map_location="cpu", weights_only=True))
model.eval()
groups = defaultdict(list)
with torch.no_grad():
    for i in range(0, len(data["images"]), 64):
        x = torch.from_numpy(data["images"][i:i+64].astype(np.float32)
                             .transpose(0,3,1,2) / 255)
        p = model(x).numpy()
        for j, pred in enumerate(p):
            idx = i+j
            if data["groups"][idx] not in HELD_OUT:
                continue
            err = np.abs((pred - data["boxes"][idx]) * [1920,1080,1920,1080])
            groups[str(data["groups"][idx])].append({
                "video_id": str(data["video_ids"][idx]),
                "frame_id": int(data["frame_ids"][idx]),
                "max_error_px_1080p": float(max(err)),
                "pred": pred.tolist(), "gt": data["boxes"][idx].tolist()})
report = {}
for group, rows in groups.items():
    errors = [r["max_error_px_1080p"] for r in rows]
    report[group] = {"samples": len(rows), "median": float(np.median(errors)),
                     "p90": float(np.quantile(errors,.9)),
                     "examples": sorted(rows, key=lambda r: -r["max_error_px_1080p"])[:3]}
path = ROOT / "dev_pingpang" / "table_eval_report.json"
path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report,ensure_ascii=False,indent=2))

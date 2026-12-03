"""Compare reference heatmap decoding with connected-component decoding.

Uses only source-group-held-out training bbox labels.  Every metric is aligned
to the middle frame of the three-frame model input.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "out" / "pydeps_gpu"), str(ROOT / "out" / "pydeps"),
                str(ROOT / "participant" / "pingpang")]
import torch  # noqa: F401,E402
import onnxruntime as ort  # noqa: E402
from participant.ball_detector import IN_H, IN_W, BallDetector  # noqa: E402


VIDEOS = ["03_001", "11_001", "20_001", "24_001"]


def components(heat: np.ndarray, threshold: float = .55):
    mask = (heat > threshold).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    found = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 1:
            continue
        yy, xx = np.nonzero(lab == i)
        w = heat[yy, xx].astype(np.float64)
        found.append((float((xx*w).sum()/w.sum()), float((yy*w).sum()/w.sum()),
                      float(w.max()), float(w.sum()), int(len(xx))))
    return found


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(
        str(ROOT / "participant" / "pingpang" / "participant" / "weights" / "ball.onnx"),
        sess_options=opts, providers=["CUDAExecutionProvider"])
    print(sess.get_providers(), flush=True)
    dummy = np.zeros((1,9,IN_H,IN_W), np.float32)
    sess.run(None, {"input": dummy})
    all_rows = []
    for vid in VIDEOS:
        group, clip = vid.split("_")
        doc = json.loads((ROOT / "pp_train_data" / "annotations" / group /
                          f"{clip}.json").read_text(encoding="utf-8"))
        gt = {}
        for f in doc["frames"]:
            bb = [b for a in f["annotations"] if a["label"] == "ball"
                  for b in a["bbox_xyxy"]]
            if len(bb) == 1:
                b = bb[0]
                gt[f["frame_id"]] = ((b[0]+b[2])/2, (b[1]+b[3])/2)
        cap = cv2.VideoCapture(str(ROOT / "pp_train_data" / doc["video_path"]))
        blank = BallDetector._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        buf = [blank, blank]
        fid = 0
        rows = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            buf.append(BallDetector._normalize(rgb))
            buf = buf[-3:]
            inp = np.concatenate(buf)[None]
            heat = sess.run(None, {"input": inp})[0][0,1]
            hits = components(heat)
            mask = heat > .7
            if mask.any():
                yy, xx = np.nonzero(mask)
                w = heat[yy,xx].astype(np.float64)
                base = [float((xx*w).sum()/w.sum()),float((yy*w).sum()/w.sum()),
                        float(w.max())]
            else:
                base = None
            def convert(v):
                return [v[0]*doc["frame_width"]/IN_W,
                        v[1]*doc["frame_height"]/IN_H, v[2]] if v else None
            rows.append({"video_id": vid, "frame_id": fid-1,
                         "gt": gt.get(fid-1), "base": convert(base),
                         "candidates": [convert(h) + [h[3],h[4]] for h in hits]})
            fid += 1
        cap.release()
        print(vid, len(rows), flush=True)
        all_rows.extend(rows)
    out = ROOT / "dev_pingpang" / "ball_eval_rows.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {}
    for variant in ("base", "mass", "peak"):
        per_video = defaultdict(lambda: {"gt":0,"found":0,"hit10":0,"hit20":0,
                                         "hit50":0,"no_gt_pred":0})
        for row in all_rows:
            if row["frame_id"] < 0:
                continue
            if variant == "base":
                pred = row["base"]
            else:
                c = row["candidates"]
                pred = max(c,key=lambda p:p[3] if variant == "mass" else p[2]) if c else None
            s = per_video[row["video_id"]]
            if row["gt"] is not None:
                s["gt"] += 1
                if pred:
                    s["found"] += 1
                    d = float(np.hypot(pred[0]-row["gt"][0],pred[1]-row["gt"][1]))
                    for th in (10,20,50):
                        s[f"hit{th}"] += d <= th
            elif pred:
                s["no_gt_pred"] += 1
        report[variant] = dict(per_video)
    report_path = ROOT / "dev_pingpang" / "ball_eval_report.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

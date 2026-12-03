"""Render candidates with nearby original frames and training boxes for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def objects(frame, label):
    return [b for a in frame["annotations"] if a["label"] == label
            for b in a["bbox_xyxy"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    group, clip = args.video_id.split("_")
    doc = json.loads((ROOT / "pp_train_data" / "annotations" / group /
                      f"{clip}.json").read_text(encoding="utf-8"))
    queue = [json.loads(line) for line in (ROOT / "dev_pingpang" /
             "review_queue.jsonl").read_text(encoding="utf-8").splitlines()
             if json.loads(line)["video_id"] == args.video_id]
    cap = cv2.VideoCapture(str(ROOT / "pp_train_data" / doc["video_path"]))
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frames.append(image)
    cap.release()
    ann = {f["frame_id"]: f for f in doc["frames"]}
    boxes = [objects(f, "table")[0] for f in doc["frames"] if objects(f, "table")]
    table = np.median(np.array(boxes), axis=0) if boxes else np.array(
        [doc["frame_width"]*.25, doc["frame_height"]*.3,
         doc["frame_width"]*.75, doc["frame_height"]*.7])
    tw, th = table[2]-table[0], table[3]-table[1]
    x1 = max(0, int(table[0]-.7*tw))
    x2 = min(doc["frame_width"], int(table[2]+.7*tw))
    y1 = max(0, int(table[1]-1.7*th))
    y2 = min(doc["frame_height"], int(table[3]+.8*th))
    pages = []
    for start in range(0, min(len(queue), args.limit), 12):
        rows = []
        for q in queue[start:start+12]:
            pieces = []
            for offset in (-3, -1, 0, 1, 3):
                fid = min(max(q["frame_id"]+offset, 0), len(frames)-1)
                image = frames[fid].copy()
                box = objects(ann[fid], "table")
                if box:
                    bx = [int(v) for v in box[0]]
                    cv2.rectangle(image, (bx[0],bx[1]), (bx[2],bx[3]), (255,0,255), 2)
                balls = objects(ann[fid], "ball")
                for b in balls:
                    px,py = int((b[0]+b[2])/2), int((b[1]+b[3])/2)
                    cv2.circle(image, (px,py), 10, (0,255,255), 2)
                    cv2.circle(image, (px,py), 2, (0,0,255), -1)
                crop = cv2.resize(image[y1:y2, x1:x2], (400,240))
                title = f'{q["candidate_id"]} f={fid} {q["source"]}'
                cv2.putText(crop, title, (4,19), cv2.FONT_HERSHEY_SIMPLEX,
                            .45, (255,255,255), 2)
                cv2.putText(crop, title, (4,19), cv2.FONT_HERSHEY_SIMPLEX,
                            .45, (0,0,0), 1)
                pieces.append(crop)
            rows.append(np.hstack(pieces))
        pages.append(np.vstack(rows))
    output = ROOT / "dev_pingpang" / "review_images"
    output.mkdir(exist_ok=True)
    for i, image in enumerate(pages):
        path = output / f"{args.video_id}_{i+1:02}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(path)


if __name__ == "__main__":
    main()

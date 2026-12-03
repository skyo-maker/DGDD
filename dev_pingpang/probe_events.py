"""Inspect weak trajectory event proposals on training bbox tracks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))
from participant.event_logic import BallPoint, infer_events  # noqa: E402


def ball_points(doc):
    points = []
    for f in doc["frames"]:
        boxes = [b for a in f["annotations"] if a["label"] == "ball"
                 for b in a["bbox_xyxy"]]
        if len(boxes) == 1:
            b = boxes[0]
            points.append(BallPoint(f["frame_id"], (b[0]+b[2])/2,
                                    (b[1]+b[3])/2, 1))
    return points


def main():
    for vid in ["00_001", "13_001", "24_001", "03_001", "11_001"]:
        group, clip = vid.split("_")
        doc = json.loads((ROOT / "pp_train_data" / "annotations" / group /
                          f"{clip}.json").read_text(encoding="utf-8"))
        points = ball_points(doc)
        events = infer_events(points, doc["frame_width"], doc["frame_height"],
                              doc["num_frames"])
        print(vid, [e.frame_id for e in events])


if __name__ == "__main__":
    main()

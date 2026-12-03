"""Generate a broad human review queue from training bbox trajectories.

These proposals are never event ground truth.  The queue deliberately includes
uniform frame windows to audit failures of the motion proposal rule.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "pp_train_data" / "annotations"


def frame_objects(frame: dict, label: str) -> list[list[float]]:
    return [b for a in frame["annotations"] if a["label"] == label
            for b in a["bbox_xyxy"]]


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def proposals(doc: dict) -> list[dict]:
    n = doc["num_frames"]
    points = [None] * n
    tables = [None] * n
    for frame in doc["frames"]:
        f = frame["frame_id"]
        balls = frame_objects(frame, "ball")
        table = frame_objects(frame, "table")
        if len(balls) == 1:
            points[f] = center(balls[0])
        if table:
            tables[f] = table[0]
    # Static broadcast camera: a missing table box can use the median of the
    # annotated boxes in the same video; this is for review only.
    good_tables = [t for t in tables if t]
    default_table = [sorted(t[k] for t in good_tables)[len(good_tables)//2]
                     for k in range(4)] if good_tables else None
    raw = []
    for f, p in enumerate(points):
        if p is None:
            continue
        before = next(((d, points[f-d]) for d in (1, 2, 3)
                       if f-d >= 0 and points[f-d] is not None), None)
        after = next(((d, points[f+d]) for d in (1, 2, 3)
                      if f+d < n and points[f+d] is not None), None)
        if before is None or after is None:
            continue
        db, pb = before
        da, pa = after
        vy0 = (p[1] - pb[1]) / db
        vy1 = (pa[1] - p[1]) / da
        vx0 = (p[0] - pb[0]) / db
        vx1 = (pa[0] - p[0]) / da
        bend = math.hypot(vx1-vx0, vy1-vy0)
        # A bounce can be a y extremum or a sharp change of 2-D velocity.
        # Keep loose thresholds; humans will assign the event type.
        turn = max(0.0, vy0) * max(0.0, -vy1)
        table = tables[f] or default_table
        if table:
            tw = table[2] - table[0]
            th = table[3] - table[1]
            inside = (table[0] - .18*tw <= p[0] <= table[2] + .18*tw
                      and table[1] - .5*th <= p[1] <= table[3] + .4*th)
        else:
            inside = True
        if inside and (turn >= 1.0 or bend >= 12.0):
            raw.append({"frame_id": f, "x": round(p[0], 2),
                        "y": round(p[1], 2), "turn": round(turn, 2),
                        "bend": round(bend, 2),
                        "score": round(math.sqrt(turn) + .25*bend, 2),
                        "source": "motion"})
    # Suppress only for the review queue, not for final event inference.
    chosen = []
    for item in sorted(raw, key=lambda x: -x["score"]):
        if all(abs(item["frame_id"] - q["frame_id"]) > 3 for q in chosen):
            chosen.append(item)
    for f in range(8, n, 20):
        if all(abs(f - q["frame_id"]) > 5 for q in chosen):
            p = points[f]
            chosen.append({"frame_id": f, "x": round(p[0], 2) if p else None,
                           "y": round(p[1], 2) if p else None,
                           "turn": None, "bend": None, "score": None,
                           "source": "coverage"})
    for i, item in enumerate(sorted(chosen, key=lambda x: x["frame_id"])):
        item["video_id"] = doc["video_id"]
        item["candidate_id"] = f'{doc["video_id"]}_{i:03}'
        item["label"] = "unreviewed"  # contact / racket / other / uncertain
        item["confirmed_frame_id"] = None
        item["confirmed_x"] = None
        item["confirmed_y"] = None
        item["occluded"] = None
        item["table_edge"] = None
        item["notes"] = ""
    return sorted(chosen, key=lambda x: x["frame_id"])


def main() -> None:
    queue = []
    counts = {}
    for path in sorted(ANN.glob("*/*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        entries = proposals(doc)
        queue.extend(entries)
        counts[doc["video_id"]] = {
            "motion": sum(q["source"] == "motion" for q in entries),
            "coverage": sum(q["source"] == "coverage" for q in entries),
        }
    out = ROOT / "dev_pingpang" / "review_queue.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for item in queue:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"total": len(queue),
                      "motion": sum(q["source"] == "motion" for q in queue),
                      "coverage": sum(q["source"] == "coverage" for q in queue),
                      "videos": len(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Mask consecutive annotated ball centers and compare interpolation with holding the last point."""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def load_tracks():
    audit = json.loads((ROOT / "dev_pingpang/audit.json").read_text(encoding="utf-8"))
    for clip in audit["train"]:
        vid = clip["video_id"]
        group, number = vid.split("_")
        doc = json.loads((ROOT / f"pp_train_data/annotations/{group}/{number}.json")
                         .read_text(encoding="utf-8"))
        ticks = np.asarray(clip["pts_ticks"])
        assert len(ticks) == len(doc["frames"]) and np.all(np.diff(ticks) > 0)
        xy = np.full((len(ticks), 2), np.nan)
        for idx, frame in enumerate(doc["frames"]):
            assert frame["frame_id"] == idx
            boxes = [b for a in frame["annotations"] if a["label"] == "ball"
                     for b in a["bbox_xyxy"]]
            if len(boxes) == 1:
                b = boxes[0]
                xy[idx] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        yield xy * 720 / doc["frame_height"], ticks * float(Fraction(clip["time_base"]))


def summarize(windows):
    hold = np.concatenate([w[0] for w in windows])
    linear = np.concatenate([w[1] for w in windows])
    return {"windows": len(windows), "masked_frames": len(linear),
            "p50_endpoint_span_ms": float(np.median([w[2] for w in windows]) * 1000),
            "last_center_hit10_720": int(sum(hold <= 10)),
            "linear_hit5_720": int(sum(linear <= 5)), "linear_hit10_720": int(sum(linear <= 10)),
            "linear_p50_error_720": float(np.median(linear)),
            "linear_p90_error_720": float(np.percentile(linear, 90))}


def main():
    tracks = list(load_tracks())
    results = {"clips": len(tracks), "gaps": {}}
    for gap in (1, 3, 5):
        windows, moving = [], []
        for xy, times in tracks:
            i = 0
            while i + gap + 1 < len(times):
                end = i + gap + 1
                known = xy[i:end + 1]
                if not np.isfinite(known).all():
                    i += 1
                    continue
                span = times[end] - times[i]
                frac = (times[i + 1:end] - times[i]) / span
                interp = known[0] + np.outer(frac, known[-1] - known[0])
                hold = np.linalg.norm(known[1:-1] - known[0], axis=1)
                linear = np.linalg.norm(known[1:-1] - interp, axis=1)
                record = (hold, linear, span)
                windows.append(record)
                if np.linalg.norm(known[-1] - known[0]) >= 10:
                    moving.append(record)
                i = end + 1
        results["gaps"][str(gap)] = {"all": summarize(windows),
                                     "endpoints_10px_apart": summarize(moving)}
    (OUT / "gap_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

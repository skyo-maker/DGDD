"""Measure real video ball localization. Run with python -m rally3d.tracking.evaluate."""

import argparse
import json
from pathlib import Path

import av
import numpy as np

from .annotations import read_annotations
from .ball import BallTracker


def score_clip(data, clip):
    group, name = clip.split("_")
    tracker = BallTracker()
    times = []
    with av.open(str(data / "rallies_videos" / group / f"{name}.mp4")) as video:
        for frame in video.decode(video=0):
            times.append(float(frame.pts * frame.time_base))
            tracker.add(frame.to_ndarray(format="rgb24"))
        width, height = video.streams.video[0].width, video.streams.video[0].height
    observed = tracker.finish(times)
    labels, _ = read_annotations(data / "annotations" / group / f"{name}.json",
                                 width, height, len(times))
    errors = [np.hypot(p["x"] - q["x"], p["y"] - q["y"]) * 720 / height
              for p, q in zip(observed, labels) if p and q]
    return {
        "clip": clip, "frames": len(times), "labeled": sum(bool(p) for p in labels),
        "found_on_labeled": len(errors), "hit5_at_720h": sum(e <= 5 for e in errors),
        "hit10_at_720h": sum(e <= 10 for e in errors), "over50_at_720h": sum(e > 50 for e in errors),
        "detected_P50_P90_at_720h": np.percentile(errors, [50, 90]).tolist() if errors else [],
        "found_on_unlabeled": sum(bool(p) and not q for p, q in zip(observed, labels)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("pp_train_data"))
    parser.add_argument("clips", nargs="*", default=["03_002", "11_002", "20_002", "24_002"])
    args = parser.parse_args()
    for clip in args.clips:
        print(json.dumps(score_clip(args.data, clip), default=int), flush=True)


if __name__ == "__main__":
    main()

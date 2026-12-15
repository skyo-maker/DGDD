"""Import the project's per-frame training boxes, keeping original pixel units."""

import json
from pathlib import Path

import numpy as np


def read_annotations(path, width, height, n_frames):
    """Return per-frame balls and players. Ambiguous/missing balls remain None."""
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (doc.get("frame_width"), doc.get("frame_height"), doc.get("num_frames")) != (
        width, height, n_frames
    ):
        raise ValueError("标注声明的宽、高或帧数与解码视频不一致")
    balls = [None] * n_frames
    players = [[] for _ in range(n_frames)]
    seen = set()
    for frame in doc["frames"]:
        fid = frame["frame_id"]
        if type(fid) is not int or not 0 <= fid < n_frames or fid in seen:
            raise ValueError(f"重复或越界的标注帧号 {fid}")
        seen.add(fid)
        centers = []
        for group in frame["annotations"]:
            label = group.get("label")
            if label not in ("ball", "player"):
                continue
            for box in group.get("bbox_xyxy", []):
                if len(box) != 4 or not np.isfinite(box).all():
                    raise ValueError(f"无效的标注框，第 {fid} 帧")
                x0, y0, x1, y1 = map(float, box)
                if not x0 < x1 or not y0 < y1:
                    continue
                x, y = (x1 + x0) / 2, (y1 + y0) / 2
                if label == "ball" and 0 <= x < width and 0 <= y < height:
                    centers.append((x, y))
                if label == "player":
                    clipped = [max(0., x0), max(0., y0), min(float(width), x1), min(float(height), y1)]
                    if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                        players[fid].append({"box": clipped})
        if len(centers) == 1:
            x, y = centers[0]
            balls[fid] = {"x": x, "y": y, "confidence": 1., "source": "annotation"}
    return balls, players

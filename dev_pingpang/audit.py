"""Audit the training videos and frame annotations without changing the entry package."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "out" / "pydeps"))
import av


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "pp_train_data"
PUBLIC = ROOT / "participant" / "pingpang" / "public_data"


def audit_one(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    video = TRAIN / doc["video_path"]
    annotated = {int(f["frame_id"]): f for f in doc["frames"]}
    labels = Counter()
    ball_missing = 0
    ball_multi = 0
    table_missing = 0
    for frame in doc["frames"]:
        seen = defaultdict(int)
        for a in frame["annotations"]:
            n = len(a["bbox_xyxy"])
            labels[a["label"]] += n
            seen[a["label"]] += n
        ball_missing += seen["ball"] == 0
        ball_multi += seen["ball"] > 1
        table_missing += seen["table"] == 0
    rec = {
        "video_id": doc["video_id"], "source_group": path.parent.name,
        "video_path": doc["video_path"], "exists": video.exists(),
        "width": doc["frame_width"], "height": doc["frame_height"],
        "declared_frames": doc["num_frames"], "annotation_frames": len(annotated),
        "frame_ids_contiguous": sorted(annotated) == list(range(doc["num_frames"])),
        "ball_missing": ball_missing, "ball_multi": ball_multi,
        "table_missing": table_missing, "labels": dict(labels),
    }
    if video.exists():
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            pts = [f.pts for f in container.decode(stream)]
            tb = float(stream.time_base)
            delta = [(b - a) * tb for a, b in zip(pts, pts[1:]) if a is not None and b is not None]
            rec.update({
                "decoded_frames": len(pts), "stream_fps": str(stream.average_rate),
                "time_base": str(stream.time_base),
                "pts_ticks": pts,
                "pts_missing": sum(p is None for p in pts),
                "pts_monotonic": all(b > a for a, b in zip(pts, pts[1:]) if a is not None and b is not None),
                "min_delta_s": min(delta) if delta else None,
                "max_delta_s": max(delta) if delta else None,
            })
    return rec


def main() -> None:
    files = sorted((TRAIN / "annotations").glob("*/*.json"))
    records = [audit_one(p) for p in files]
    groups = defaultdict(list)
    for r in records:
        groups[r["source_group"]].append(r["video_id"])
    pub = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))["videos"]
    summary = {
        "train_videos": len(records),
        "public_videos": len(pub),
        "train_frames": sum(r["decoded_frames"] for r in records if r["exists"]),
        "train_ball_annotated_frames": sum(r["labels"].get("ball", 0) for r in records),
        "train_ball_missing_frames": sum(r["ball_missing"] for r in records),
        "train_table_missing_frames": sum(r["table_missing"] for r in records),
        "resolutions": dict(Counter(f'{r["width"]}x{r["height"]}' for r in records)),
        "fps": dict(Counter(r.get("stream_fps") for r in records)),
        "nominal_fps_bins": dict(Counter(str(round(float(Fraction(r["stream_fps"]))))
                                         for r in records)),
        "source_groups": {k: len(v) for k, v in groups.items()},
        "missing_videos": [r["video_id"] for r in records if not r["exists"]],
        "frame_count_mismatch": [r["video_id"] for r in records if r.get("decoded_frames") != r["declared_frames"]],
        "noncontiguous_annotation": [r["video_id"] for r in records if not r["frame_ids_contiguous"]],
        "nonmonotonic_pts": [r["video_id"] for r in records if not r.get("pts_monotonic")],
        "nonconstant_pts": [r["video_id"] for r in records if r.get("min_delta_s") is not None and abs(r["max_delta_s"] - r["min_delta_s"]) > 0.0001],
        "public_frames": sum(v["n_frames"] for v in pub),
        "public_resolutions": dict(Counter(f'{v["width"]}x{v["height"]}' for v in pub)),
    }
    out = ROOT / "dev_pingpang" / "audit.json"
    out.write_text(json.dumps({"summary": summary, "train": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

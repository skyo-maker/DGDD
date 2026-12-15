"""NA07: Full 154-video annotation & boundary distribution audit profiler."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "dev_pingpang" / "audit.json"
PUBLIC_MANIFEST_PATH = ROOT / "participant" / "pingpang" / "public_data" / "manifest.json"
OUT_PROFILE_PATH = ROOT / "dev_pingpang" / "data_distribution_profile.json"


def build_distribution_profile() -> dict[str, Any]:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    public_manifest = json.loads(PUBLIC_MANIFEST_PATH.read_text(encoding="utf-8"))
    records = audit["train"]

    total_frames = sum(int(r["declared_frames"]) for r in records)
    total_ann_frames = sum(int(r["annotation_frames"]) for r in records)

    label_counts: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()
    fps_nominal_counts: Counter[str] = Counter()
    vfr_videos: list[str] = []
    ball_missing_videos: list[dict[str, Any]] = []
    ball_multi_videos: list[dict[str, Any]] = []
    table_missing_videos: list[dict[str, Any]] = []
    doubles_candidates: list[str] = []

    for r in records:
        vid = r["video_id"]
        res = f"{r['width']}x{r['height']}"
        res_counts[res] += 1

        fps_frac = Fraction(r["stream_fps"])
        fps_nom = str(round(float(fps_frac)))
        fps_nominal_counts[fps_nom] += 1

        if r.get("min_delta_s") is not None and abs(r["max_delta_s"] - r["min_delta_s"]) > 1e-4:
            vfr_videos.append(vid)

        labels = r.get("labels", {})
        for k, v in labels.items():
            label_counts[k] += int(v)

        n_f = max(1, int(r["declared_frames"]))
        # Heuristic: > 2.5 player boxes per frame indicates doubles or multi-person background.
        if labels.get("player", 0) / n_f > 2.5:
            doubles_candidates.append(vid)

        if r.get("ball_missing", 0) > 0:
            ball_missing_videos.append({"video_id": vid, "missing_frames": r["ball_missing"], "total_frames": n_f})
        if r.get("ball_multi", 0) > 0:
            ball_multi_videos.append({"video_id": vid, "multi_ball_frames": r["ball_multi"], "total_frames": n_f})
        if r.get("table_missing", 0) > 0:
            table_missing_videos.append({"video_id": vid, "missing_frames": r["table_missing"], "total_frames": n_f})

    ball_total = label_counts.get("ball", 0)
    table_total = label_counts.get("table", 0)
    player_total = label_counts.get("player", 0)

    profile = {
        "schema": "dgdd_na07_distribution_profile_v1",
        "dataset": {
            "train_videos": len(records),
            "public_videos": len(public_manifest["videos"]),
            "total_declared_frames": total_frames,
            "total_annotation_frames": total_ann_frames,
        },
        "coverage": {
            "ball_boxes_total": ball_total,
            "ball_frame_coverage": round((total_frames - sum(r["ball_missing"] for r in records)) / max(1, total_frames), 4),
            "table_boxes_total": table_total,
            "table_frame_coverage": round((total_frames - sum(r["table_missing"] for r in records)) / max(1, total_frames), 4),
            "player_boxes_total": player_total,
            "label_totals": dict(label_counts),
        },
        "scales": {
            "resolutions": dict(res_counts),
            "n_720p": sum(cnt for res, cnt in res_counts.items() if res.endswith("x720")),
            "n_1080p": sum(cnt for res, cnt in res_counts.items() if res.endswith("x1080")),
        },
        "temporal": {
            "nominal_fps_distribution": dict(fps_nominal_counts),
            "vfr_video_count": len(vfr_videos),
            "vfr_videos": vfr_videos,
        },
        "anomalies_and_subsets": {
            "doubles_or_crowded_count": len(doubles_candidates),
            "doubles_or_crowded_videos": doubles_candidates,
            "ball_multi_video_count": len(ball_multi_videos),
            "ball_multi_top10": sorted(ball_multi_videos, key=lambda x: -x["multi_ball_frames"])[:10],
            "ball_missing_top10": sorted(ball_missing_videos, key=lambda x: -x["missing_frames"])[:10],
            "table_missing_top10": sorted(table_missing_videos, key=lambda x: -x["missing_frames"])[:10],
        },
    }
    return profile


def main() -> None:
    profile = build_distribution_profile()
    OUT_PROFILE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PROFILE_PATH}")
    print(
        f"  Videos: {profile['dataset']['train_videos']} | "
        f"720p={profile['scales']['n_720p']}, 1080p={profile['scales']['n_1080p']} | "
        f"Ball coverage={profile['coverage']['ball_frame_coverage']:.2%}, "
        f"VFR={profile['temporal']['vfr_video_count']}"
    )


if __name__ == "__main__":
    main()

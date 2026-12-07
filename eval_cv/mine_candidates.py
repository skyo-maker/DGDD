"""NB06: Mine high-recall motion & boundary candidates from pp_train_data (154 videos)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_cv import find_pp_train_data  # noqa: E402


def frame_objects(frame: dict, label: str) -> list[list[float]]:
    return [b for a in frame.get("annotations", []) if a.get("label") == label for b in a.get("bbox_xyxy", [])]


def box_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def point_to_box_dist(px: float, py: float, box: list[float]) -> float:
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return math.hypot(dx, dy)


def mine_video_candidates(doc: dict, fold: int, source_group: str,
                          with_coverage: bool = False) -> list[dict]:
    n = int(doc["num_frames"])
    w = float(doc["frame_width"])
    h = float(doc["frame_height"])
    sx = 1920.0 / w
    sy = 1080.0 / h

    points_raw: list[tuple[float, float] | None] = [None] * n
    points_1080: list[tuple[float, float] | None] = [None] * n
    tables: list[list[float] | None] = [None] * n
    players: list[list[list[float]]] = [[] for _ in range(n)]

    for frame in doc["frames"]:
        f = int(frame["frame_id"])
        if not (0 <= f < n):
            continue
        balls = frame_objects(frame, "ball")
        if len(balls) == 1:
            cx, cy = box_center(balls[0])
            points_raw[f] = (cx, cy)
            points_1080[f] = (cx * sx, cy * sy)
        tbls = frame_objects(frame, "table")
        if tbls:
            tables[f] = tbls[0]
        players[f] = frame_objects(frame, "player")

    good_tables = [t for t in tables if t is not None]
    default_table = (
        [sorted(t[k] for t in good_tables)[len(good_tables) // 2] for k in range(4)]
        if good_tables else None
    )

    raw: list[dict] = []
    for f, p in enumerate(points_1080):
        if p is None:
            continue
        before = next(((d, points_1080[f - d]) for d in (1, 2, 3)
                       if f - d >= 0 and points_1080[f - d] is not None), None)
        after = next(((d, points_1080[f + d]) for d in (1, 2, 3)
                      if f + d < n and points_1080[f + d] is not None), None)
        is_boundary = (f <= 4 or f >= n - 5)

        if before is None or after is None:
            if is_boundary and (before is not None or after is not None):
                # Capture truncated start/end bounce candidates.
                d, q = before if before is not None else after
                vy = (p[1] - q[1]) / d if before is not None else (q[1] - p[1]) / d
                vx = (p[0] - q[0]) / d if before is not None else (q[0] - p[0]) / d
                spd = math.hypot(vx, vy)
                if spd >= 8.0:
                    raw.append({
                        "frame_id": f,
                        "turn": 0.0,
                        "jump": round(-vy if after is not None else vy, 2),
                        "bend": round(spd, 2),
                        "score": round(0.4 * spd, 2),
                        "source": "boundary",
                    })
            continue

        db, pb = before
        da, pa = after
        vx0 = (p[0] - pb[0]) / db
        vy0 = (p[1] - pb[1]) / db
        vx1 = (pa[0] - p[0]) / da
        vy1 = (pa[1] - p[1]) / da

        jump = vy0 - vy1  # downward-to-upward impulse in 1080p px/frame
        bend = math.hypot(vx1 - vx0, vy1 - vy0)
        turn = max(0.0, vy0) * max(0.0, -vy1)

        if turn >= 1.0 or jump >= 6.0 or bend >= 10.0:
            raw.append({
                "frame_id": f,
                "turn": round(turn, 2),
                "jump": round(jump, 2),
                "bend": round(bend, 2),
                "score": round(math.sqrt(turn) + 0.5 * max(0.0, jump) + 0.2 * bend, 2),
                "source": "motion",
            })

    # Local suppression within +-3 frames (for queue diversity, not inference).
    chosen: list[dict] = []
    for item in sorted(raw, key=lambda x: -x["score"]):
        if all(abs(item["frame_id"] - q["frame_id"]) > 3 for q in chosen):
            chosen.append(item)

    if with_coverage:
        for f in range(8, n, 25):
            if points_1080[f] is not None and all(abs(f - q["frame_id"]) > 5 for q in chosen):
                chosen.append({
                    "frame_id": f,
                    "turn": None,
                    "jump": None,
                    "bend": None,
                    "score": 0.0,
                    "source": "coverage",
                })

    chosen.sort(key=lambda x: x["frame_id"])
    vid = doc["video_id"]
    # Deterministically mark ~15% of videos for dual-reviewer kappa overlap.
    vid_num = int(vid.split("_")[-1])
    grp_num = int(source_group) if source_group.isdigit() else 0
    overlap_15pct = ((grp_num * 7 + vid_num) % 7 == 0)

    out: list[dict] = []
    for idx, item in enumerate(chosen):
        f = int(item["frame_id"])
        px, py = points_raw[f]
        px1080, py1080 = points_1080[f]
        tbl = tables[f] or default_table
        if tbl is not None:
            tw = tbl[2] - tbl[0]
            th = tbl[3] - tbl[1]
            in_table = bool(
                tbl[0] - 0.18 * tw <= px <= tbl[2] + 0.18 * tw
                and tbl[1] - 0.50 * th <= py <= tbl[3] + 0.40 * th
            )
        else:
            in_table = True

        # Filter out non-table obvious background motion unless boundary.
        if not in_table and item["source"] == "motion" and item["score"] < 12.0:
            continue

        p_dists = [
            point_to_box_dist(px1080, py1080, [pb[0] * sx, pb[1] * sy, pb[2] * sx, pb[3] * sy])
            for pb in players[f]
        ]
        min_pdist = round(min(p_dists), 1) if p_dists else None

        if item["source"] == "boundary":
            hint = "boundary"
        elif not in_table or (min_pdist is not None and min_pdist <= 35.0):
            hint = "near_player_or_outside"
        else:
            hint = "likely_contact"

        out.append({
            "candidate_id": f"{vid}_{len(out):03d}",
            "video_id": vid,
            "source_group": source_group,
            "fold": fold,
            "overlap_15pct": overlap_15pct,
            "video_path": doc["video_path"],
            "frame_id": f,
            "num_frames": n,
            "frame_width": int(w),
            "frame_height": int(h),
            "x": round(px, 2),
            "y": round(py, 2),
            "x_1080": round(px1080, 2),
            "y_1080": round(py1080, 2),
            "in_table": in_table,
            "min_player_dist_1080": min_pdist,
            "turn": item["turn"],
            "jump": item["jump"],
            "bend": item["bend"],
            "score": item["score"],
            "source": item["source"],
            "auto_hint": hint,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="NB06: Mine loose 6-class review candidates from 154 training videos.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--splits", default=str(ROOT / "eval_cv" / "folds_25groups.json"))
    ap.add_argument("--out", default=str(ROOT / "eval_cv" / "event_queue_154.jsonl"))
    ap.add_argument("--with-coverage", action="store_true", help="Include sparse non-motion coverage samples")
    args = ap.parse_args()

    data_dir = find_pp_train_data(args.data_dir)
    splits_path = Path(args.splits)
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file missing: {splits_path}. Run eval_cv/splits.py first.")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    v2f = splits["video_to_fold"]

    queue: list[dict] = []
    by_fold = Counter()
    by_hint = Counter()
    by_source = Counter()
    n_videos = 0

    for ann_path in sorted((data_dir / "annotations").glob("*/*.json")):
        doc = json.loads(ann_path.read_text(encoding="utf-8"))
        vid = doc["video_id"]
        src_grp = ann_path.parent.name
        fold = int(v2f[vid])
        entries = mine_video_candidates(doc, fold, src_grp, with_coverage=args.with_coverage)
        queue.extend(entries)
        n_videos += 1
        by_fold[fold] += len(entries)
        for e in entries:
            by_hint[e["auto_hint"]] += 1
            by_source[e["source"]] += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in queue:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    overlap_cnt = sum(1 for q in queue if q["overlap_15pct"])
    print(json.dumps({
        "videos": n_videos,
        "total_candidates": len(queue),
        "overlap_15pct_candidates": overlap_cnt,
        "by_fold": dict(sorted(by_fold.items())),
        "by_source": dict(by_source),
        "by_auto_hint": dict(by_hint),
        "out": str(out_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

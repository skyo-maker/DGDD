"""New A's canonical source-group folds; the public clips are a regression suite."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "dev_pingpang" / "audit.json"
PUBLIC_MANIFEST_PATH = ROOT / "participant" / "pingpang" / "public_data" / "manifest.json"
OUT_SPLIT_PATH = ROOT / "dev_pingpang" / "cv_folds_5.json"


def build_group_kfold(n_splits: int = 5) -> dict[str, Any]:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    public_manifest = json.loads(PUBLIC_MANIFEST_PATH.read_text(encoding="utf-8"))

    train_records = audit["train"]
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_records:
        by_group[rec["source_group"]].append(rec)

    # Keep the accepted A fold assignments exactly reproducible.
    group_stats = []
    for gid, recs in by_group.items():
        n_1080 = sum(1 for r in recs if r["height"] >= 1080)
        n_frames = sum(int(r["declared_frames"]) for r in recs)
        group_stats.append((gid, len(recs), n_1080, n_frames))

    group_stats.sort(key=lambda x: (-x[1], -x[3], -x[2], x[0]))

    folds: list[dict[str, Any]] = [
        {"fold": f, "source_groups": [], "video_ids": [], "n_videos": 0, "n_1080p": 0, "n_frames": 0}
        for f in range(n_splits)
    ]

    for gid, n_vid, n_1080, n_frames in group_stats:
        # Balance video count and frame count first, then 1080p count.
        target = min(folds, key=lambda f: (f["n_videos"], f["n_frames"], f["n_1080p"], f["fold"]))
        target["source_groups"].append(gid)
        target["video_ids"].extend(sorted(r["video_id"] for r in by_group[gid]))
        target["n_videos"] += n_vid
        target["n_1080p"] += n_1080
        target["n_frames"] += n_frames

    for f in folds:
        f["source_groups"].sort()
        f["video_ids"].sort()

    # Verify zero source-group leakage and full coverage.
    all_groups = [g for f in folds for g in f["source_groups"]]
    all_videos = [v for f in folds for v in f["video_ids"]]
    assert len(all_groups) == len(set(all_groups)) == len(by_group), "Source group leakage detected"
    assert len(all_videos) == len(set(all_videos)) == len(train_records), "Video coverage mismatch"

    public_videos = [
        {
            "video_id": v["video_id"],
            "path": v["path"],
            "angle": v.get("angle"),
            "fps": v.get("fps"),
            "width": v.get("width"),
            "height": v.get("height"),
            "n_frames": v.get("n_frames"),
        }
        for v in public_manifest["videos"]
    ]

    doc = {
        "schema": "dgdd_source_folds_v1",
        "n_splits": n_splits,
        "n_train_videos": len(train_records),
        "n_source_groups": len(by_group),
        "folds": folds,
        "public_regression": {
            "name": public_manifest.get("name", "pingpang_landing_v1_public"),
            "n_videos": len(public_videos),
            "videos": public_videos,
        },
    }
    return doc


def load_fold_split(fold_id: int, split_path: Path = OUT_SPLIT_PATH) -> tuple[list[str], list[str]]:
    doc = json.loads(split_path.read_text(encoding="utf-8"))
    if fold_id not in {f["fold"] for f in doc["folds"]}:
        raise ValueError(f"Unknown validation fold: {fold_id}")
    val_ids: list[str] = []
    train_ids: list[str] = []
    for f in doc["folds"]:
        if f["fold"] == fold_id:
            val_ids.extend(f["video_ids"])
        else:
            train_ids.extend(f["video_ids"])
    assert not (set(train_ids) & set(val_ids)), "Train/Val overlap"
    return sorted(train_ids), sorted(val_ids)


def main() -> None:
    doc = build_group_kfold(n_splits=5)
    OUT_SPLIT_PATH.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_SPLIT_PATH} ({doc['n_train_videos']} train videos across {doc['n_source_groups']} source groups)")
    for f in doc["folds"]:
        print(
            f"  Fold {f['fold']}: {f['n_videos']} videos, {f['n_1080p']} 1080p, "
            f"{f['n_frames']} frames, groups={f['source_groups']}"
        )
    print(f"  Public regression: {doc['public_regression']['n_videos']} videos")


if __name__ == "__main__":
    main()

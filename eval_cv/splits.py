"""Generate or sync fixed 5-fold GroupKFold split across the 25 pp_train_data source groups."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_cv import find_pp_train_data  # noqa: E402


def build_group_kfold(ann_dir: Path, n_folds: int = 5) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(ann_dir.glob("*/*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        vid = doc["video_id"]
        src_group = path.parent.name
        groups[src_group].append({
            "video_id": vid,
            "source_group": src_group,
            "annotation_path": str(path.relative_to(ann_dir.parent)).replace("\\", "/"),
            "video_path": doc["video_path"],
            "width": int(doc["frame_width"]),
            "height": int(doc["frame_height"]),
            "num_frames": int(doc["num_frames"]),
        })

    # Greedy balanced bin-packing by descending group size (deterministic tie-break on group id).
    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_counts = [0] * n_folds
    fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
    source_group_to_fold: dict[str, int] = {}

    for src_group, items in sorted_groups:
        target_fold = min(range(n_folds), key=lambda f: (fold_counts[f], len(fold_groups[f]), f))
        fold_groups[target_fold].append(src_group)
        fold_counts[target_fold] += len(items)
        source_group_to_fold[src_group] = target_fold

    video_to_fold: dict[str, int] = {}
    folds_detail: dict[str, dict] = {}
    for f_idx in range(n_folds):
        f_groups = sorted(fold_groups[f_idx])
        vids = []
        for g in f_groups:
            for item in sorted(groups[g], key=lambda x: x["video_id"]):
                video_to_fold[item["video_id"]] = f_idx
                vids.append(item["video_id"])
        folds_detail[str(f_idx)] = {
            "source_groups": f_groups,
            "n_groups": len(f_groups),
            "n_videos": len(vids),
            "video_ids": vids,
        }

    return {
        "schema_version": 1,
        "strategy": f"{n_folds}-fold GroupKFold balanced over {len(groups)} source groups",
        "n_folds": n_folds,
        "n_groups": len(groups),
        "n_videos": len(video_to_fold),
        "source_group_to_fold": dict(sorted(source_group_to_fold.items())),
        "video_to_fold": dict(sorted(video_to_fold.items())),
        "folds": folds_detail,
    }


def sync_from_na06(na06_path: Path, ann_dir: Path) -> dict:
    """Import New-A NA06 split definition while verifying 0 group leakage."""
    raw = json.loads(na06_path.read_text(encoding="utf-8"))
    if "source_group_to_fold" in raw and "video_to_fold" in raw:
        data = raw
    elif "video_to_fold" in raw:
        v2f = {str(k): int(v) for k, v in raw["video_to_fold"].items()}
        g2f: dict[str, int] = {}
        for vid, fold in v2f.items():
            grp = vid.split("_")[0]
            if grp in g2f and g2f[grp] != fold:
                raise ValueError(f"Group leakage in {na06_path}: group {grp} spans folds {g2f[grp]} and {fold}")
            g2f[grp] = fold
        data = build_group_kfold(ann_dir, n_folds=max(v2f.values()) + 1)
        data["strategy"] = f"synced_from_{na06_path.name}"
        data["source_group_to_fold"] = dict(sorted(g2f.items()))
        data["video_to_fold"] = dict(sorted(v2f.items()))
        for f_str, f_info in data["folds"].items():
            f_idx = int(f_str)
            f_groups = sorted(g for g, fl in g2f.items() if fl == f_idx)
            f_vids = sorted(v for v, fl in v2f.items() if fl == f_idx)
            f_info.update(source_groups=f_groups, n_groups=len(f_groups), n_videos=len(f_vids), video_ids=f_vids)
    else:
        raise ValueError(f"Unsupported NA06 split JSON format in {na06_path}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate fixed 25-group 5-fold split for pp_train_data.")
    ap.add_argument("--data-dir", default=None, help="Path to pp_train_data")
    ap.add_argument("--from-na06", default=None, help="Optional NA06 split JSON from New-A track")
    ap.add_argument("--out", default=str(ROOT / "eval_cv" / "folds_25groups.json"))
    args = ap.parse_args()

    data_dir = find_pp_train_data(args.data_dir)
    ann_dir = data_dir / "annotations"
    if args.from_na06:
        split_doc = sync_from_na06(Path(args.from_na06), ann_dir)
    else:
        split_doc = build_group_kfold(ann_dir, n_folds=5)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify zero group leakage across folds.
    seen_groups: set[str] = set()
    for f_str, info in split_doc["folds"].items():
        grp_set = set(info["source_groups"])
        assert not (seen_groups & grp_set), f"Overlap in fold {f_str}"
        seen_groups |= grp_set
    assert len(split_doc["video_to_fold"]) == split_doc["n_videos"]

    print(f"Wrote {out_path}: {split_doc['n_videos']} videos, {split_doc['n_groups']} groups, {split_doc['n_folds']} folds")
    for f_str, info in split_doc["folds"].items():
        print(f"  Fold {f_str}: {info['n_videos']} videos, groups={info['source_groups']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

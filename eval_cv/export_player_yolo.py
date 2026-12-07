"""NB07: Export pp_train_data 154 videos player annotations into 5-Fold GroupKFold YOLO dataset."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_cv import find_pp_train_data


def export_player_yolo_dataset(
    pp_train_dir: Path,
    folds_path: Path,
    out_dir: Path,
    summary_only: bool = True,
    stride: int = 1,
) -> dict:
    folds_data = json.loads(folds_path.read_text(encoding="utf-8"))
    v2fold: dict[str, int] = folds_data["video_to_fold"]
    ann_root = pp_train_dir / "annotations"

    fold_stats = {f: {"videos": 0, "frames": 0, "player_boxes": 0, "table_boxes": 0, "ball_boxes": 0} for f in range(5)}
    labels_dir = out_dir / "labels"
    if not summary_only:
        labels_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(ann_root.glob("*/*.json"))
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        vid = str(data.get("video_id", f"{jf.parent.name}_{jf.stem}"))
        fold = int(v2fold.get(vid, int(jf.parent.name) % 5))
        w = max(1.0, float(data.get("frame_width", 1280)))
        h = max(1.0, float(data.get("frame_height", 720)))

        fold_stats[fold]["videos"] += 1
        vid_label_dir = labels_dir / vid
        if not summary_only:
            vid_label_dir.mkdir(parents=True, exist_ok=True)

        for frame_entry in data.get("frames", []):
            fid = int(frame_entry.get("frame_id", 0))
            if stride > 1 and (fid % stride) != 0:
                continue
            fold_stats[fold]["frames"] += 1
            yolo_lines: list[str] = []
            for ann in frame_entry.get("annotations", []):
                lbl = str(ann.get("label", ""))
                boxes = ann.get("bbox_xyxy", [])
                if lbl == "player":
                    fold_stats[fold]["player_boxes"] += len(boxes)
                    for bx in boxes:
                        x1, y1, x2, y2 = [float(v) for v in bx[:4]]
                        cx = max(0.0, min(1.0, 0.5 * (x1 + x2) / w))
                        cy = max(0.0, min(1.0, 0.5 * (y1 + y2) / h))
                        bw = max(1e-4, min(1.0, abs(x2 - x1) / w))
                        bh = max(1e-4, min(1.0, abs(y2 - y1) / h))
                        yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                elif lbl == "table":
                    fold_stats[fold]["table_boxes"] += len(boxes)
                elif lbl == "ball":
                    fold_stats[fold]["ball_boxes"] += len(boxes)
            if not summary_only and yolo_lines:
                (vid_label_dir / f"{fid:06d}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    summary = {
        "pp_train_dir": str(pp_train_dir),
        "n_videos_total": sum(v["videos"] for v in fold_stats.values()),
        "n_frames_total": sum(v["frames"] for v in fold_stats.values()),
        "n_player_boxes_total": sum(v["player_boxes"] for v in fold_stats.values()),
        "fold_stats": fold_stats,
        "summary_only": summary_only,
        "classes": {0: "player", 1: "racket"},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "yolo_player_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Always write zero-leakage fold split manifests for YOLO11n/26n training
    by_fold: dict[int, list[str]] = defaultdict(list)
    for vid, f in sorted(v2fold.items()):
        by_fold[int(f)].append(vid)
    for val_f in range(5):
        train_vids = [v for f, vs in sorted(by_fold.items()) if f != val_f for v in vs]
        val_vids = by_fold[val_f]
        yaml_txt = (
            f"# Zero-leakage NB07 YOLO11n/26n split fold {val_f}\n"
            f"path: {out_dir.as_posix()}\n"
            f"train: splits/fold{val_f}_train.txt  # {len(train_vids)} videos\n"
            f"val: splits/fold{val_f}_val.txt      # {len(val_vids)} videos\n"
            "names:\n  0: player\n  1: racket\n"
        )
        (out_dir / f"dataset_fold{val_f}.yaml").write_text(yaml_txt, encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="NB07: Export 154-video player annotations for YOLO11n/26n")
    ap.add_argument("--pp-train-dir", type=Path, default=None)
    ap.add_argument("--folds", type=Path, default=ROOT / "eval_cv" / "folds_25groups.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "eval_cv" / "outputs" / "yolo_player")
    ap.add_argument("--summary-only", action="store_true", help="Compute 5-fold stats + YAML configs without writing txt files")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    pp_dir = find_pp_train_data(args.pp_train_dir)
    res = export_player_yolo_dataset(pp_dir, args.folds, args.out_dir, summary_only=args.summary_only, stride=args.stride)
    print(f"[NB07] Videos={res['n_videos_total']} Frames={res['n_frames_total']} PlayerBoxes={res['n_player_boxes_total']}")
    for f, st in res["fold_stats"].items():
        print(f"  Fold {f}: videos={st['videos']} frames={st['frames']} player_boxes={st['player_boxes']}")


if __name__ == "__main__":
    main()

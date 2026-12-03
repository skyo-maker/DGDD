"""Score pingpang public predictions using the published matching tolerances."""

from collections import defaultdict
import json
from math import hypot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "participant" / "pingpang" / "public_data"
PRED = ROOT / "out" / "pingpang_cpu_ort" / "predictions.jsonl"


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hit(a, b):
    return (abs(a["frame_id"] - b["frame_id"]) <= 1
            and hypot(a["x"] - b["x"], a["y"] - b["y"]) <= 50)


def max_matching(predictions, gt):
    edges = [[j for j, g in enumerate(gt) if hit(p, g)] for p in predictions]
    owner = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(predictions)):
        augment(i, set())
    return set(owner.values())


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    angle = {v["video_id"]: v["angle"] for v in manifest["videos"]}
    gt_by_video = defaultdict(list)
    pred_by_video = defaultdict(list)
    for r in records(DATA / "gt_public.jsonl"):
        gt_by_video[r["video_id"]].append(r)
    for r in records(PRED):
        pred_by_video[r["video_id"]].append(r)

    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "ignored": 0})
    by_video = {}
    for vid, a in angle.items():
        pred = pred_by_video[vid]
        valid = [g for g in gt_by_video[vid] if g.get("valid", True)]
        invalid = [g for g in gt_by_video[vid] if not g.get("valid", True)]
        matched = max_matching(pred, valid)
        ignored = sum(any(hit(p, g) for g in invalid)
                      for i, p in enumerate(pred) if i not in matched)
        result = {"tp": len(matched), "fp": len(pred) - len(matched) - ignored,
                  "fn": len(valid) - len(matched), "ignored": ignored}
        by_video[vid] = {"angle": a, "predictions": len(pred), **result}
        for k, n in result.items():
            stats[a][k] += n
            stats["overall"][k] += n

    for s in stats.values():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        s["precision"] = round(tp / (tp + fp), 4) if tp + fp else 0
        s["recall"] = round(tp / (tp + fn), 4) if tp + fn else 0
        s["f1"] = round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else 0

    print(json.dumps({"by_angle": stats, "by_video": by_video},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

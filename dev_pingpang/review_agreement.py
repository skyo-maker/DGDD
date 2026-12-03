"""Summarize independent event reviews; never converts proposals to truth."""

from __future__ import annotations

import json
from collections import defaultdict
from math import hypot
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/"dev_pingpang"/"review_labels.jsonl"
if not path.exists():
    print("No human review labels yet.")
    raise SystemExit(0)
rows=[json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
by_candidate=defaultdict(list)
for row in rows:
    if row.get("candidate_id"):
        by_candidate[row["candidate_id"]].append(row)
paired=[]
for cid, items in by_candidate.items():
    reviewers={x["reviewer"] for x in items}
    if len(reviewers)<2:continue
    a,b=next((x,y) for x in items for y in items if x["reviewer"]!=y["reviewer"])
    paired.append({"candidate_id":cid,"label_agree":a["label"]==b["label"],
                   "frame_distance":abs(a["frame_id"]-b["frame_id"]),
                   "pixel_distance":hypot(a["x"]-b["x"],a["y"]-b["y"])
                   if None not in (a["x"],a["y"],b["x"],b["y"]) else None})
report={"reviewed_rows":len(rows),"unique_candidates":len(by_candidate),
        "double_reviewed":len(paired),
        "label_agreement":sum(x["label_agree"] for x in paired)/len(paired) if paired else None,
        "contact_spacetime_agreement":(
            sum(x["label_agree"] and x["frame_distance"]<=1 and
                x["pixel_distance"] is not None and x["pixel_distance"]<=50
                for x in paired)/len(paired) if paired else None)}
print(json.dumps(report,ensure_ascii=False,indent=2))

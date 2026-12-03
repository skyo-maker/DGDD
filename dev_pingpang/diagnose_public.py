"""Diagnostic distances for already accepted public predictions (approximate rules)."""

from __future__ import annotations

import json
from collections import defaultdict
from math import hypot
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'participant'/'pingpang'/'public_data'
PRED=ROOT/'out'/'pingpang_threaded'/'predictions.jsonl'

def records(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()]

manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['videos']
angle={v['video_id']:v['angle'] for v in manifest}
pred=defaultdict(list);gt=defaultdict(list)
for x in records(PRED):pred[x['video_id']].append(x)
for x in records(DATA/'gt_public.jsonl'):
    if x.get('valid',True):gt[x['video_id']].append(x)
matched_by_angle=defaultdict(list)
by_video={}
for vid in angle:
    p,g=pred[vid],gt[vid]
    edges=[[j for j,q in enumerate(g) if abs(x['frame_id']-q['frame_id'])<=1
            and hypot(x['x']-q['x'],x['y']-q['y'])<=50] for x in p]
    owner={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in range(len(p)):augment(i,set())
    pairs=[]
    for j,i in owner.items():
        row={'pred_frame':p[i]['frame_id'],'gt_frame':g[j]['frame_id'],
             'frame_error':abs(p[i]['frame_id']-g[j]['frame_id']),
             'pixel_error':hypot(p[i]['x']-g[j]['x'],p[i]['y']-g[j]['y'])}
        pairs.append(row);matched_by_angle[angle[vid]].append(row)
    by_video[vid]={'angle':angle[vid],'matches':pairs,
                   'unmatched_gt_frames':[q['frame_id'] for j,q in enumerate(g) if j not in owner],
                   'unmatched_pred_frames':[x['frame_id'] for i,x in enumerate(p) if i not in owner.values()]}
summary={}
for a,rows in matched_by_angle.items():
    frame=[x['frame_error'] for x in rows];pixel=[x['pixel_error'] for x in rows]
    summary[a]={'tp':len(rows),'frame_error_median':float(np.median(frame)),
                'frame_error_p90':float(np.quantile(frame,.9)),
                'pixel_error_median':round(float(np.median(pixel)),1),
                'pixel_error_p90':round(float(np.quantile(pixel,.9)),1)}
report={'summary':summary,'by_video':by_video}
path=ROOT/'dev_pingpang'/'public_diagnostics.json'
path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(summary,ensure_ascii=False,indent=2))

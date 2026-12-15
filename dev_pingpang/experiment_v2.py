"""Offline, reproducible development scoring and trajectory diagnostics."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'participant'/'pingpang'), str(ROOT/'out')]
from score_pingpang_public import records, hit, max_matching
DATA = ROOT/'participant'/'pingpang'/'public_data'
MANIFEST = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['videos']
GT = defaultdict(list)
for g in records(DATA/'gt_public.jsonl'):
    GT[g['video_id']].append(g)

def score_counts(pred, truth, ignore_mode='any'):
    """Same maximum matching for historical V2 and the 85-point evaluation."""
    if ignore_mode not in {'any', 'one_to_one', 'none'}:
        raise ValueError(f'Unknown ignore mode: {ignore_mode}')
    stats = defaultdict(lambda: dict(tp=0,fp=0,fn=0,ignored=0))
    by_video = {}
    for v in MANIFEST:
        vid = v['video_id']
        pp = pred.get(vid,[])
        gg = [g for g in truth[vid] if g.get('valid',True)]
        invalid = [g for g in truth[vid] if not g.get('valid',True)]
        matched = max_matching(pp,gg)
        left = [p for i,p in enumerate(pp) if i not in matched]
        if ignore_mode == 'any':
            ignored = sum(any(hit(p,g) for g in invalid) for p in left)
        elif ignore_mode == 'one_to_one':
            ignored = len(max_matching(left, invalid))
        else:
            ignored = 0
        rec = dict(tp=len(matched),fp=len(pp)-len(matched)-ignored,fn=len(gg)-len(matched),ignored=ignored)
        by_video[vid]=rec
        for k in rec: stats[v['angle']][k]+=rec[k]
    for r in stats.values():
        r['f1']=2*r['tp']/max(1,2*r['tp']+r['fp']+r['fn'])
    return dict(by_angle=dict(stats), by_video=by_video)

def score(pred, fps=None):
    result = score_counts(pred, GT)
    accuracy = 25*sum(r['f1'] for r in result['by_angle'].values())
    result['accuracy'] = accuracy
    if fps is not None:
        effective = fps*4
        speed = min(25,max(0,1+(effective-1)*24/49))
        result.update(local_fps=fps,effective_fps=effective,speed_score=speed,total_score=accuracy+speed)
    return result

def load_tracks():
    return json.loads((ROOT/'dev_pingpang'/'public_tracks.json').read_text())

def inspect():
    tracks=load_tracks()
    for vid in ['v000001','v000019','v000095']:
        points={p['frame_id']:p for p in tracks[vid]}
        print('\n',vid)
        for g in GT[vid]:
            if not g.get('valid',True):continue
            f=g['frame_id']
            print('GT',f,round(g['x']),round(g['y']),[(i,round(points[i]['x'],1),round(points[i]['y'],1)) for i in range(f-3,f+4) if i in points])

if __name__=='__main__':
    inspect()

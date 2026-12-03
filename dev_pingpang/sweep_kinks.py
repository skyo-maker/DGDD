"""Small, declared public development ablations; not independent test results."""
import json
from copy import deepcopy
from math import ceil
from experiment_v2 import ROOT,score,GT,hit
from kink_study import select
O=ROOT/'dev_pingpang'/'iteration2'
props=json.loads((O/'kinks.json').read_text())
def run(table=None,**args):
    data=deepcopy(props)
    for pp in data.values():
        for p in pp:p['frame_id']=int(ceil(p['t']))
    out={vid:select([p for p in pp if -.8<=p['accel']<=6 and p['vy']>-8],table=table[vid] if table else None,**args) for vid,pp in data.items()}
    return score(out),out
if __name__=='__main__':
    table=json.loads((O/'public_geometry.json').read_text()) if (O/'public_geometry.json').exists() else None
    for th in [10,15,20]:
        for ratio in [.5,1,2]:
            s,p=run(table,jump=th,ratio=ratio)
            print(th,ratio,round(s['accuracy'],2),s['by_angle'])
    s,p=run(table,jump=15,ratio=1)
    for vid,pp in p.items():
        matched=[q for q in pp if any(hit(q,g) for g in GT[vid])]
        print(vid,'TP',len(matched),'FP',[(q['frame_id'],round(q['x']),round(q['y'])) for q in pp if q not in matched], 'FN',[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(q,g) for q in pp)])

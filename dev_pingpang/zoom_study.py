import json
import numpy as np
from math import ceil
from experiment_v2 import ROOT,MANIFEST,load_tracks,score,GT,hit
from kink_study import proposals,select
O=ROOT/'dev_pingpang'/'iteration2'

def event_box(rows,t):
    closest=sorted(rows,key=lambda r:abs(r['frame_id']-t))[:3]
    return np.median([r['box'] for r in closest],axis=0)

def selected(cand,geometry,adaptive=False):
    good=[]
    for p in cand:
        if adaptive:
            physical=-.8<=p['accel']<=max(6,.1*p['jump']) and p['vy']>-8
            err=max(6,.075*p['jump'])
        else:physical=-.8<=p['accel']<=6 and p['vy']>-8;err=6
        if not physical or p['error']>err:continue
        box=event_box(geometry,p['t'])
        if not (box[0]-20<=p['x']<=box[2]+20 and box[1]-20<=p['y']<=box[3]+20):continue
        good.append(p)
    return select(good,jump=15,ratio=.5,error=100)

if __name__=='__main__':
    orig=load_tracks();zoom=json.loads((O/'zoom_tracks.json').read_text());geometry=json.loads((O/'dynamic_geometry.json').read_text())
    for mode in ['original','zoom','fill','average']:
        tracks={}
        for vid,pp in orig.items():
            if mode=='original':tracks[vid]=pp;continue
            if mode=='zoom':tracks[vid]=zoom[vid];continue
            table={p['frame_id']:p.copy() for p in pp}
            for p in zoom[vid]:
                f=p['frame_id']
                if f not in table:table[f]=p
                elif mode=='average' and np.hypot(table[f]['x']-p['x'],table[f]['y']-p['y'])<25:
                    table[f]['x']=(table[f]['x']+p['x'])/2;table[f]['y']=(table[f]['y']+p['y'])/2
            tracks[vid]=sorted(table.values(),key=lambda p:p['frame_id'])
        cand={v['video_id']:proposals(tracks[v['video_id']],v['n_frames']) for v in MANIFEST}
        for pp in cand.values():
            for p in pp:p['frame_id']=ceil(p['t'])
        for adaptive in [False,True]:
            pred={vid:selected(pp,geometry[vid],adaptive) for vid,pp in cand.items()}
            s=score(pred);print(mode,'adaptive',adaptive,round(s['accuracy'],2),s['by_angle'])
            for vid,pp in pred.items():
                fp=[p['frame_id'] for p in pp if not any(hit(p,g) for g in GT[vid])]
                fn=[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(p,g) for p in pp)]
                if fp or fn:print(vid,'FP',fp,'FN',fn)
        (O/(mode+'_zoom_kinks.json')).write_text(json.dumps(cand))
        (O/(mode+'_zoom_tracks.json')).write_text(json.dumps(tracks))

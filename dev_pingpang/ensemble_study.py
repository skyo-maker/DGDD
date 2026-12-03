"""Temporal output voting, followed by the same event rule for fair comparison."""
import json
import numpy as np
from math import ceil
from experiment_v2 import ROOT,MANIFEST,GT,score,hit
from kink_study import proposals,select
O=ROOT/'dev_pingpang'/'iteration2'

def merge(rows,n_frames,mode='vote'):
    track=[]
    for f in range(n_frames):
        lists=[rows[f+2-c][c] for c in range(3)]
        cc=[(c,np.array(p)) for c,pp in enumerate(lists) for p in pp if p[2]>.55]
        if not cc:continue
        if mode=='middle':
            pp=lists[1]
            if not pp:continue
            p=max(pp,key=lambda p:p[3]);best=np.array(p[:3])
        else:
            options=[]
            for c,p in cc:
                near=[(j,q) for j,q in cc if np.linalg.norm(p[:2]-q[:2])<22]
                weights=np.array([(1.5 if j==1 else 1)*q[2] for j,q in near])
                confidence=sum(weights)
                pos=np.average(np.array([q[:2] for _,q in near]),axis=0,weights=weights)
                if mode=='median':pos=np.median([q[:2] for _,q in near],axis=0)
                options.append((confidence, np.r_[pos,max(q[2] for _,q in near)]))
            best=max(options,key=lambda p:p[0])[1]
        track.append(dict(frame_id=f,x=float(best[0]),y=float(best[1]),confidence=float(best[2])))
    return track

if __name__=='__main__':
    data=json.loads((O/'multichannel.json').read_text());boxes=json.loads((O/'public_geometry.json').read_text())
    for mode in ['middle','vote','median']:
        tracks={v['video_id']:merge(data[v['video_id']],v['n_frames'],mode) for v in MANIFEST}
        cand={v['video_id']:proposals(tracks[v['video_id']],v['n_frames']) for v in MANIFEST}
        for pp in cand.values():
            for p in pp:p['frame_id']=ceil(p['t'])
        pred={vid:select([p for p in pp if -.8<=p['accel']<=6 and p['vy']>-8],jump=15,ratio=.5,table=boxes[vid]) for vid,pp in cand.items()}
        print(mode,score(pred),flush=True)
        (O/(mode+'_tracks.json')).write_text(json.dumps(tracks))
        (O/(mode+'_kinks.json')).write_text(json.dumps(cand))
        (O/(mode+'_pred.json')).write_text(json.dumps(pred))
        for vid,pp in pred.items():
            fp=[p['frame_id'] for p in pp if not any(hit(p,g) for g in GT[vid])]
            fn=[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(p,g) for p in pp)]
            if fp or fn:print(vid,'FP',fp,'FN',fn)

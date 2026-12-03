import json
import numpy as np
from experiment_v2 import ROOT,MANIFEST,GT,hit,score
from ensemble_study import merge
from physics_study import fit_events,choose
O=ROOT/'dev_pingpang'/'iteration2'
data=json.loads((O/'multichannel.json').read_text());base=json.loads((O/'vote_tracks.json').read_text());geometry=json.loads((O/'dynamic_geometry.json').read_text())
for support in [1,2,3]:
    tracks={}
    for v in MANIFEST:
        vid=v['video_id'];pts=[]
        for p in base[vid]:
            f=p['frame_id'];voters=[]
            for c in range(3):
                for q in data[vid][f+2-c][c]:
                    if q[2]>.55 and np.hypot(q[0]-p['x'],q[1]-p['y'])<22:
                        voters.append(c);break
            if len(voters)>=support:pts.append(p)
        tracks[vid]=pts
    cand={v['video_id']:fit_events(tracks[v['video_id']],v['n_frames'],2.5,4) for v in MANIFEST}
    pred={vid:choose(pp,geometry[vid]) for vid,pp in cand.items()}
    s=score(pred);print('support',support,s['accuracy'],s['by_angle'])
    for vid,pp in pred.items():
        fp=[p['frame_id'] for p in pp if not any(hit(p,g) for g in GT[vid])]
        fn=[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(p,g) for p in pp)]
        if fp or fn:print(vid,'FP',fp,'FN',fn)
    (O/f'support{support}_tracks.json').write_text(json.dumps(tracks))
    (O/f'support{support}_candidates.json').write_text(json.dumps(cand))

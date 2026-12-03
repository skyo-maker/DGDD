import json
import cv2
import numpy as np
from experiment_v2 import ROOT,GT,hit,score
from physics_study import choose
O=ROOT/'dev_pingpang'/'iteration2'
geometry=json.loads((O/'dynamic_geometry.json').read_text());polygons=json.loads((O/'public_polygons.json').read_text())
cand=json.loads((O/'physical_vote_2.5_4.json').read_text())
pred={vid:choose(pp,geometry[vid]) for vid,pp in cand.items()}
for margin in [None,10,20,30]:
    filtered={}
    for vid,pp in pred.items():
        poly=polygons[vid]
        if poly is not None and margin is not None:
            pp=[p for p in pp if cv2.pointPolygonTest(np.array(poly,np.float32),(p['x'],p['y']),True)>=-margin]
        filtered[vid]=pp
    s=score(filtered);print('margin',margin,'accuracy',s['accuracy'],s['by_angle'])
    for vid,pp in filtered.items():
        fp=[p['frame_id'] for p in pp if not any(hit(p,g) for g in GT[vid])]
        fn=[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(p,g) for p in pp)]
        if fp or fn:print(vid,'FP',fp,'FN',fn)
